# Magnetic-field control of collective decay and coherent exchange in ferromagnetic planar cavities

Code and data for the paper by O. J. Kwon. The calculation uses the gyrotropic Polder tensor to model two conducting ferromagnetic films separated by a 3 µm gap.

## Main results

Figure 4 shows the cavity corrections for a **single pair** in **mHz**. Table 2 includes the free-space contributions and gives the total spectral differences at each bias and their changes. For two spins 3 µm apart along the magnetization with the reference film parameters, raising the bias from 16.5 to 40 mT reduces the linewidth difference and increases the frequency difference between the two modes.

| Probe | Change in linewidth difference (mHz) | Change in frequency difference (mHz) |
| --- | ---: | ---: |
| Fixed 2.87 GHz, surface-normal moment | −0.512 | +0.541 |
| Upper NV transition | −0.844 | +0.713 |
| Lower NV transition | −0.545 | +1.112 |

Both differences use the symmetric mode minus the antisymmetric mode. To reproduce the changes in Table 2 to the precision shown, subtract the 16.5 mT value from the 40 mT value and double the result for each coupling. Use `parallel_cross_mHz` and `parallel_exchange_mHz` in [the fixed-frequency scan](tensor/bias_scan.csv), and `cross_sc_mHz` and `exchange_sc_mHz` in [the NV endpoints](nv_following/tensor_endpoints.csv) for each branch. [Figure 4 data](tensor/fig4_spin_pair.csv) already include the factor of two.

With the reference film parameters, the frequency separation divided by the mean lifetime-limited linewidth rises from 0.30 to 1.26 for the fixed probe, from 0.61 to 1.30 for the upper NV transition and from 0.46 to 2.40 for the lower transition. Whether two peaks are visible in a measured spectrum also depends on additional broadening and the relative strengths of the two modes.

At 6 µm with the reference film parameters, the fixed-frequency cross-decay correction changes sign near 19.67 mT. Both circular transitions of aligned nitrogen-vacancy (NV) centers retain positive corrections throughout the sampled interval as their frequencies follow the bias.

At 7.2 µm the lower NV correction changes sign once for independent walls (36.19 mT) and twice in the full cavity (23.65 and 34.51 mT). At 16.5 mT, multiple reflections shift the first spatial zero from 6.86 to 8.34 µm. The red dashed curve in Figure 5(b) shows the independent-wall boundary. The shading refers to the full cavity.

## Quick start

Use Python 3.10 or later. Run each command block from the project root.

```sh
python3 -m pip install -r requirements.txt
python3 tensor/reproduce_main_figures.py --from-data
python3 sign_map/figure5.py --output Fig5_sign_map.pdf
python3 tensor/check_maxwell.py
python3 nv_following/validate_circular.py
python3 referee_checks/returns.py
python3 referee_checks/mode_ratio.py --equal-area-peaks --sensitivity
python3 referee_checks/film_sensitivity.py
python3 referee_checks/measurement_limits.py
python3 referee_checks/intra_exchange.py
```

The first two scripts redraw Figures 1–4 and Figure 5, respectively, as PDFs in the project root. Omit `--from-data` to recalculate the figure tables using the archived 3 µm bias scan. The Maxwell and circular-projection checks print JSON. The reflection check compares the two independent walls with the full cavity. The mode-ratio check computes the total widths and frequency separation at both biases. The film-sensitivity check varies Gilbert damping and tests the nonconducting limit. The measurement check evaluates the single-pair examples in Sec. 5.1 and Appendix D. The last command reports the spatial variation of direct exchange within each ensemble.

The commands below that redirect output or specify a CSV filename overwrite the corresponding local data files.

## `tensor/` — main results (Figs. 1–4, Appendix C tensor checks)

- `cayley_hamilton_scan.py` generates `bias_scan.csv`, the 3 μm bias scan from 3 to 70 mT used in Fig. 4(a,b) and the scalar comparison.
- `compare_maxwell.py` is an independent film-eigenmode Maxwell solver. `reproduce_main_figures.py` uses it to compute Figs. 2 and 3 and the 6 μm curve in Fig. 4(c), and draws Figs. 1–4 (`--from-data` redraws them from the `fig*.csv` tables).
- `check_maxwell.py` prints the checks archived in `maxwell_validation.json`. It records the reflection-coefficient limits, the Damon–Eshbach pole, quadrature refinement, and agreement between the two solvers stated in Appendix C.

See [the tensor calculation guide](tensor/README.md) for column definitions and commands.

## `nv_following/` — aligned NV transitions and surface-pinning sensitivity

`circular_response.py` evaluates the circular projection at each transition frequency using the wall solver in the sibling `tensor/` directory. The endpoint table gives the single-pair rates at 3 µm for both transitions. The 6 µm scan contains 95 fields per transition. `validate_circular.py` checks the projection, scalar limit and quadrature. `compare_pinning.py` generates the finite-exchange sensitivity estimates for free and fully pinned surfaces. The computational conventions and CSV units are given in `CIRCULAR_PROJECTION.md` and `exchange_validation.md`.

```sh
cd nv_following
python3 circular_response.py --output tensor_endpoints.csv
python3 circular_response.py --distance-um 6 --range 16.5 40 .25 --order 24 --nphi 96 --output tensor_6um_scan.csv
python3 validate_circular.py > validation.json
python3 compare_pinning.py 36 160 > pinning_fine.csv
```

## `sign_map/` — zeros of the cross-decay correction (Fig. 5)

The [calculation guide](sign_map/README.md) describes the four distance scans, full-azimuth checks and material controls. The map and control tables give the single-pair scattering correction in mHz. Panel (c) displays it in µHz. The additional check in `sign_map/extra_checks.py` reproduces the two zeros for a circular probe fixed at 1.90 GHz and the linewidth comparison in Sec. 5. The 1.90 GHz probe is separate from the three curves in Fig. 5(c).

The [single-wall check](sign_map/single_wall.csv) tracks the first spatial zero with either wall removed. At 7.00 µm the initial lower NV frequency is held fixed, giving two crossings. A separate example at 7.006 µm follows the lower NV frequency and gives three crossings. Neither example is a curve in Figure 5(c). Recompute in a writable copy with the following commands.

```sh
cd sign_map
python3 -B scan.py
python3 -B figure5_controls.py
python3 -B extra_checks.py
python3 -B single_wall.py
python3 -B sensitivity.py
python3 -B figure5.py --output ../Fig5_sign_map.pdf
```

## `fixed_frequency_72/` — fixed circular probes and the lower NV trajectory

The [supplementary frequency map](fixed_frequency_72/frequency_window.pdf) overlays the lower NV trajectory on the zero contour at 7.2 µm. Two reversals occur inside 16.5–40 mT at fixed frequencies between about 1.775 and 2.022 GHz. Holding the initial NV frequency fixed puts the second zero at 55.25 mT. The [calculation guide](fixed_frequency_72/README.md) gives the full sweep, grid checks and conductivity controls for Sections 4.3 and 5.2. To check the roots by full-azimuth integration and redraw the supplementary map from the archived tables, run

```sh
python3 -B fixed_frequency_72/verify.py
python3 -B fixed_frequency_72/plot.py
```

## `nv_disk_average/` — finite ensemble size

[Disk averages](nv_disk_average/disk_average.csv) are projections onto uniform excitations of two disks with 1,000 aligned NV centers each. Their centers lie 3 µm apart along the magnetization. The calculation averages the scattering response over all inter-disk pairs using the squared disk form factor for diameters from 0 to 3 µm.

In the point limit, the projected changes in **Hz** have the same numerical values as the single-pair results in **mHz** because the uniform projection multiplies equal pair couplings by 1,000. Interpreting these projections as the splitting of two uniform modes requires negligible mixing with other modes.

```sh
cd nv_disk_average
python3 disk_average.py > disk_average.csv
```

## `random_nv/` — spectra of randomly populated disks (Sec. 4.4, Appendix C)

For ten fixed layouts of 1,000 aligned NV centers per disk, the solver diagonalizes the full complex matrix at both biases on each branch. The two drive phases excite many modes. The first-moment difference in the symmetric integration limit equals twice the projected exchange in Hz, even when the peaks depend on the full line shape. The [calculation guide](random_nv/README.md) describes the checks and [reference results](random_nv/results.csv).

Run in a writable copy. The commands regenerate the kernel tables and pole files, check all 40 first-moment differences and compare the projected and peak-based changes with the reference CSV.

```sh
cd random_nv
python3 -B kernel.py
for s in 1 -1; do
  python3 -B solve.py "$s" 12345 12346 12347 12348 12349 12350 12351 12352 12353 12354
done
python3 -B readout.py
python3 -B figures.py  # optional plots
```

## `referee_checks/` — sensitivity and mode projections

These commands print numerical results without modifying the reference data.

```sh
python3 referee_checks/diagnostics.py
python3 referee_checks/angular.py
python3 referee_checks/returns.py
python3 referee_checks/scalar_control.py
python3 referee_checks/boundary_subspace.py
python3 referee_checks/mode_ratio.py --equal-area-peaks --sensitivity
python3 referee_checks/film_sensitivity.py
python3 referee_checks/measurement_limits.py
python3 referee_checks/intra_exchange.py
```

- `diagnostics.py` varies film and substrate conductivities together, separates frequency and polarization effects, and projects a uniform source disk onto two receiving profiles, 1 and 2x/R, where x is measured from the receiver center. Branches 0, +1 and −1 denote the fixed zz probe and upper and lower NV transitions. The disk output gives coupling matrix elements in Hz, before the factor of two for mode differences. The odd-to-uniform ratios measure relative matrix elements and do not predict spectral errors.
- `returns.py` defines the multiple-reflection contribution as the full cavity scattering response minus the sum of the two isolated-wall responses. It retains all reflections inside each film and solves the cavity equations directly without assuming convergence of a round-trip series. On two quadrature grids it checks all three probes at 3 µm, adding the free-space term once. At 6 µm it locates the fixed-frequency zero, checks the cancellation there and resolves the diagonal and helicity-dependent contributions at 40 mT and 2.87 GHz.

  Changes in the symmetric-minus-antisymmetric linewidth difference at 3 µm from 16.5 to 40 mT depend on the film parameters. Only the parameters shown change from their reference values.

  | Probe and condition | Sum of first returns (mHz) | Full cavity (mHz) |
  |---|---:|---:|
  | Fixed frequency, reference | +0.022 | −0.512 |
  | Fixed frequency, both film and substrate conductivities doubled | −0.136 | −0.618 |
  | Lower NV, reference | −0.337 | −0.545 |
  | Lower NV, α = 0.0216 | +0.084 | −0.101 |

- `angular.py` decomposes the full fixed-frequency zz response after all round trips. Its three entries (mHz per pair) give the angular mean weighted by the Bessel function, the directional remainder and their sum.
- `scalar_control.py` changes the linear loss coefficient of the scalar denominator from twice the Kittel frequency to twice the bias frequency plus the magnetization frequency. It scans 3–70 mT in 0.05 mT steps and refines the minimum and sign changes.
- `boundary_subspace.py` locates the 6 µm fixed-frequency zz zeros for free and pinned spins with exchange stiffness 8.2 pJ/m. It propagates the electromagnetic and magnetization fields across each film and checks the residual at each zero with the film eigenmode solver in `nv_following/exchange_walls.py`.
- `film_sensitivity.py` varies one material parameter at a time in the local Polder model. With Gilbert damping α = 0.030 the fixed-frequency zero at 6 µm moves to 17.54 mT. With α = 0.0216 the upper NV correction crosses zero near 38.74 mT. The script also locates the damping at which this correction vanishes at 40 mT and checks the 3 µm decay trends when both conductivities vanish. At 3 µm it checks the ratio of frequency separation to mean linewidth for both damping values. Add `--combined` to test simultaneous changes in damping and conductivity. These are sensitivity tests for the model.
- `measurement_limits.py` uses the single-pair rates at 3 µm to compute how much common Lorentzian broadening would bring the mean linewidth up to the frequency separation. It also checks the field-to-frequency conversion, Ramsey requirements for four independent frequency estimates in one day with negligible dead time, and the maximum difference in survival probabilities after separate preparation of the two collective states. The survival calculation assumes lifetime-limited decay. Its predicted contrast does not include readout inefficiency.
- `mode_ratio.py` recomputes the local and pair responses at 3 µm for the three probes on two quadrature grids. The mean of the symmetric and antisymmetric full widths at half maximum equals the local decay rate in the lifetime-limited model. The dimensionless ratio uses the full frequency separation, including free-space exchange. The `--sensitivity` option checks the ratios at 16.5 and 40 mT for free and pinned surfaces with exchange stiffness and for doubled and tripled film and substrate conductivities in the local model. As an optional readout example at 40 mT in the reference model, the incoherent sum of two lifetime-limited Lorentzians gives two maxima for all three probes at equal integrated intensities. At a symmetric-to-antisymmetric area ratio of 1/4, only the lower NV transition retains two maxima. These counts describe a combined spectrum without additional broadening.
- `intra_exchange.py` computes quasistatic dipolar exchange sums for 1000 aligned NV centers per realization. For each geometry it reports the median and quartiles of the unscaled within-sample median absolute deviation over 40 independent placements (seed 12345). The 3 µm disk gives 386 Hz. This statistic measures row-sum variation and does not predict a linewidth.

## `scalar_reference/` — scalar comparison model

The [scalar benchmark](scalar_reference/README.md) reproduces the static image-series check in Appendix B and the convergence checks in Appendix C. Its historical plot filenames belong to the scalar calculation. Use `tensor/reproduce_main_figures.py` for Figures 1–4 and `sign_map/figure5.py` for Figure 5.
