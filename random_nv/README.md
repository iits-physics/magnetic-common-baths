# Two random coplanar NV disks

Run these commands in a writable copy of `random_nv/` in the extracted reproduction archive or `validation/random_nv/` in the manuscript workspace. Keep the sibling directories in place. The calculation uses `referee_checks/intra_exchange.py`, `nv_following/circular_response.py`, the tensor solver and `nv_disk_average/disk_average.csv`. Install the packages in the archive's top-level requirements.txt first.

```sh
python3 -B kernel.py
for s in 1 -1; do
  python3 -B solve.py "$s" 12345 12346 12347 12348 12349 12350 12351 12352 12353 12354
done
python3 -B readout.py
python3 -B figures.py  # optional plots
```

The four kernel caches are reused if present. For a fresh quadrature run use a fresh copy without kernel_*.npz. The independent finer direct quadrature in kernel.py verifies the interpolated kernel and the continuous disk average. The solver checks the pole expansion against direct linear solves for seed 12345. The archive supplies the reference `results.csv`. Running both branches generates the ten coordinate tables and 40 pole files required for analysis. The two branches can run in parallel after kernel.py has finished.

## Checks for Sec. 4.3 and Appendix C

For each bias, layout and transition, `readout.py` computes the first-moment difference D1 in the symmetric integration limit. For poles z, residues R and added FWHM w (in Hz), it compares the real part of the sum of `(z - iw/2)(R_plus - R_minus)` with twice the sum of the **interdisk** elements of J + Jsc divided by 1,000. The two residue columns each sum to unity. The code checks both w = 0 and 10,000 Hz to within 0.00001 Hz. The bias difference of D1 agrees with the change due to the cavity alone to within 0.00002 Hz because the direct exchange is fixed. A finite integration window need not reproduce D1.

The script compares the projected and peak-based observables for all 20 rows with `results.csv` to within 0.00001 Hz and writes `results_recomputed.csv` separately. At w = 10 kHz the median changes in FWHM difference and peak-frequency difference are (−0.85, +0.59) Hz and (−0.65, +1.11) Hz for the upper and lower branches. At w = 100 Hz the lower-branch FWHM difference increases in nine layouts. These widths use the nearest half-height crossings of the main peak. A Lorentzian fit can give a different sign depending on the fit window.

## Model
Ten independent layouts. Each contains 1,000 points per disk, uniform in area, radii 1.5 µm, centers 3 µm apart on x. Geometry and pair identities are fixed between all biases and both NV branches. See `xy*.csv` (A then B). No imposed minimum separation. Rare nearest neighbors below 1 nm should not be interpreted as a realistic materials model. All axes aligned, no static disorder other than positions. The two NV transitions are calculated separately. Local Polder with the reference parameters, weak excitation, zero thermal occupation approximation. No hyperfine structure, strain, readout noise, or additional nonuniform damping. The coherent interaction includes all intra- and interdisk direct dipolar exchange in the quasistatic approximation and scattering exchange. Free-space damping uses its leading long-wavelength value. Offsets exclude the bare transition and common on-site shift at each bias.

To recover the matrices in Hz use make(seed) in geometry.py and matrices(xy,s,b) in kernel.py, with s=+1 (upper) or -1 (lower) and b=16.5 or 40 mT. The matrix M = J + Jsc - i Gamma/2 in solve.py has 2,000 complex eigenvalues. Line centers are Re(z) and natural FWHM are -2 Im(z). Very weak MHz-offset poles can be narrower than double precision eigenvalue accuracy. In layouts with a spurious negative width the narrow widths are recomputed using the normalized eigenvector expectation of Gamma. Do not infer precise linewidths of far-detuned dark states. All 40 matrices can be reconstructed from the supplied inputs.

## Readout
The two columns of D in geometry.py give normalized real uniform drives with equal or opposite phases on the two disks. The same vector is used for detection. The scalar absorption is -Im[D^T ((f+iL/2)I-M)^(-1) D]/pi for each column. L is a common added Lorentzian FWHM (Hz), equivalently Lorentzian spectral smoothing. It is a scenario parameter, not a measured NV linewidth. This does not model arbitrary static spin-to-spin detuning. With disorder both channels access the same poles. Two envelope maxima need not correspond to different eigenmodes.

Each `poles*.npz` file contains z, complex residues R (transpose normalization for a complex symmetric M), squared overlaps W, projected cavity terms proj, and normalization checks. overlap for seed 12345 compares equal frequency ranks against the 16.5 mT modes. Other seeds do not store eigenvector overlaps. `curve_*` gives the plotted spectra, `local*` gives the intrinsic peak near 138.5 Hz. This example is selected by drive overlap, not absolute peak height. Readout can be regenerated directly from z and R.

results.csv has one row per seed and branch. project_dW and project_df are the uniform-mode projections, not the eigenmode spectrum. max_pct is maximum squared drive overlap in percent at 16.5 mT. eff_plus/minus are inverse participation estimates from normalized squared overlaps. same_max checks whether both phases select the same largest overlap at each bias. near_dW and near_df follow the nearest frequency to the strongest joint overlap at 16.5 mT, a diagnostic only. `W<L>` is the average FWHM of four spectra. `dW<L>` and `df<L>` use the peak and contiguous FWHM about the main central maximum for each drive, with L=100,1000,10000,100000 Hz. Differences are (in phase minus opposite phase) at 40 mT minus the same difference at 16.5 mT. In structured spectra the half-maximum width is shape dependent. The frequency grid brackets the peak and the derivative and half-height roots are refined. Results compare noiseless predictions, not precision or detection probabilities.
