# Polder-film comparison at the cavity midplane

The calculation holds the geometry, conductivity, Gilbert coefficient, saturation magnetization, probe transition frequency and real z-directed moment fixed at the values in Table 1 of the paper. Both uniform film magnetizations follow the same in-plane applied field. The main comparison uses a separation parallel to this field, as drawn in Figure 1. The perpendicular result rotates the probe separation by 90 degrees.

The local Polder tensor uses the internal bias field in its constitutive law. Matching tangential fields across both surfaces generates the dynamical demagnetizing field and the dipolar Damon–Eshbach modes. The two conducting substrates are nonmagnetic. The calculation includes TE/TM conversion, retardation, both in-plane wave-vector directions, and cavity round trips. It omits exchange stiffness, surface pinning, magnetization domains, and temperature variation of the material coefficients. The temperature sets the negligible thermal occupation as in the scalar benchmark.

## Main manuscript figures

Run `python3 reproduce_main_figures.py` with NumPy, SciPy and Matplotlib to generate Figures 1–4. The script computes the single-wall reflection, the pair distance scan and the six-micrometre bias scan, and uses the archived three-micrometre scan below. It writes the four PDFs to the parent directory. Use `--from-data` to redraw the figures from the three `fig*.csv` tables. Figure 2 uses a positive transverse wave vector along y and magnetization along positive x with the time convention exp(−iωt).

## Outputs

- The 1,341 rows of `bias_scan.csv` run from 3 to 70 mT in steps of 0.05 mT. Rates and exchange are single-pair scattering corrections, divided by 2π, in mHz.
- `fig4_spin_pair.csv` contains the single-pair cavity corrections to the symmetric-minus-antisymmetric linewidth and frequency differences in mHz. They equal twice the cross decay and twice the exchange correction, respectively. Figure 4 plots these columns directly. Its PDF retains the filename `Fig4_bright_observables.pdf`.
- `bias_comparison.png` is a separate illustration of the uniform-mode projection for 1000 spins per ensemble in the equal-coupling limit. The vertical dotted line marks 16.5 mT.
- `cayley_hamilton_scan.py` generated `bias_scan.csv`. It matches each wall with the exact transfer matrix of the gyrotropic film and uses the quadrature stated in Appendix C of the manuscript (24 Gauss–Legendre nodes on evanescent intervals with endpoints 0, 0.25, 1.5, 5, 15, 48, a separate propagating path, 32 angular midpoints per quadrant).
- `compare_maxwell.py` is an independent Maxwell solver built on film eigenmodes. `reproduce_main_figures.py` uses it for Figs. 2 and 3 and for the 6 μm curve in Fig. 4.
- `check_maxwell.py` prints the results archived in `maxwell_validation.json`. It checks the scalar Fresnel limit, the transverse Voigt boundary solution, the lossless transverse surface-mode pole against the Damon–Eshbach dispersion (kL = 0.44697568 and 0.44697564 at 8 mT), quadrature refinement of the eigenmode solver at 3, 8, 10.55, 16.5, 19.85, 40 and 70 mT for separations of 3, 6 and 8 μm, and the agreement of the eigenmode solver with `bias_scan.csv` at the same fields for both separation directions.
- At 8 mT the same check sets only the substrate conductivity to zero and locates the shift of the lower-wall transverse reflection peak from q = 0.253 to 0.683.

## Recompute

From this directory, with NumPy and SciPy installed, the following commands regenerate the archived scan, recalculate it with the independent solver, and repeat the checks. Output columns are defined in the CSV headers.

```sh
python3 cayley_hamilton_scan.py --out bias_scan.csv
python3 compare_maxwell.py --range 3 70 0.05 --model tensor --out polder-recheck.csv
python3 compare_maxwell.py --range 3 70 0.05 --model scalar --out scalar-recheck.csv
python3 check_maxwell.py > maxwell_validation.json
```

The surface-mode pole belongs to a free, lossless, nonconducting reference film and serves only as a limiting-case check. The reported cavity results use the conducting, damped films and both walls.
