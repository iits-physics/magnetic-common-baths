# Magnetic-field control of collective decay and coherent exchange in ferromagnetic planar cavities

Reproduction code and data for the paper by O. J. Kwon.

The main calculation uses the gyrotropic Polder tensor for two conducting ferromagnetic films. Figures 1–4 show the geometry and fixed-frequency response. Table 2 compares the reference probe with both circular transitions of aligned NV centers.

## Quick start

Use Python 3.10 or later. Run each command block from the project root (inside `anc/` for the arXiv source).

```sh
python3 -m pip install -r requirements.txt
python3 tensor/reproduce_main_figures.py --from-data
python3 tensor/check_maxwell.py
python3 nv_following/validate_circular.py
```

The first script redraws Figures 1–4 as PDFs in the project root. Omit `--from-data` to recalculate the figure tables using the archived 3 µm bias scan. The two checks print their results as JSON.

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

## `nv_disk_average/` — finite ensemble size

`disk_average.py` replaces each point ensemble of 1000 NV centers by a uniform midplane disk, with centers 3 µm apart along the magnetization, and recomputes the 16.5→40 mT changes of Table 2 for diameters from 0 to 3 µm. It averages over all inter-disk pairs through the squared disk form factor in wave-number space and uses the solver in the sibling `nv_following/` directory. The zero-diameter row reproduces both NV rows of Table 2.

```sh
cd nv_disk_average
python3 disk_average.py > disk_average.csv
```

## `referee_checks/` — sensitivity and mode projections

These commands print numerical results without modifying the reference data.

```sh
python3 referee_checks/diagnostics.py
python3 referee_checks/angular.py
python3 referee_checks/scalar_control.py
python3 referee_checks/boundary_subspace.py
```

- `diagnostics.py` varies film and substrate conductivities together, separates frequency and polarization effects, and projects a uniform source disk onto two receiving profiles, 1 and 2x/R, where x is measured from the receiver center. Branches 0, +1 and −1 denote the fixed zz probe and upper and lower NV transitions. The disk output gives coupling matrix elements in Hz, before the factor of two for mode differences. The odd-to-uniform ratios measure relative matrix elements and do not predict spectral errors.
- `angular.py` decomposes the full fixed-frequency zz response after all round trips. Its three entries (mHz per pair) give the angular mean weighted by the Bessel function, the directional remainder and their sum.
- `scalar_control.py` changes the linear loss coefficient of the scalar denominator from twice the Kittel frequency to twice the bias frequency plus the magnetization frequency. It scans 3–70 mT in 0.05 mT steps and refines the minimum and sign changes.
- `boundary_subspace.py` locates the 6 µm fixed-frequency zz zeros for free and pinned spins with exchange stiffness 8.2 pJ/m. It propagates the electromagnetic and magnetization fields across each film and checks the residual at each zero with the film eigenmode solver in `nv_following/exchange_walls.py`.

## `scalar_reference/` — scalar comparison model

The [scalar benchmark](scalar_reference/README.md) reproduces the static image-series check in Appendix B and the convergence checks in Appendix C. Its historical plot filenames belong to the scalar calculation. Use `tensor/reproduce_main_figures.py` for the figures in the paper.
