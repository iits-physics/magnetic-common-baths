# Figure 5. Zeros of the cavity correction to cross decay

C = δγ₁₂/(2π) is the scattering contribution to cross decay for a single
spin pair. The maps use mHz. Figure 5(c) and the single-wall table use µHz. The correction
to the symmetric-minus-antisymmetric linewidth difference is 2C.
The separation is parallel to the magnetization, and the gap is fixed at 3 µm.

## Reproduction

Run from the directory containing this guide with the sibling directories
in place. To redraw the figure from the archived data, run only the last
command. The first five commands replace the reference CSVs, so use a
writable copy. No cached arrays are required.

```sh
python3 -B scan.py
python3 -B figure5_controls.py
python3 -B extra_checks.py
python3 -B single_wall.py
python3 -B sensitivity.py
python3 -B figure5.py --output Fig5_sign_map.pdf
```

## Tables and checks

- `scan.py` generates `maps.csv` for 135 biases from 3 to 70 mT and
  351 separations from 1.5 to 12 µm for each of four cases. The labels
  `zz` and `double` denote the 2.87 GHz normal moment with the reference
  or doubled film and substrate conductivities. The labels `plus` and
  `minus` denote the upper and lower NV transitions following the bias.
  `first_mHz` sums the two isolated-wall responses. `full_mHz` includes
  all reflections. `later_mHz` is their difference (full minus first).
  The orientation average and perpendicular configuration use the full
  cavity. `boundaries.csv` gives the distance zeros from cubic interpolation
  of each scan in ρ/L. `checks.csv` compares 28 radial nodes per interval
  and 192 azimuthal subdivisions with 44 and 320 at nine biases per case.
  The azimuthal integration uses reflection and inversion symmetry.
- `figure5_controls.py` uses the full azimuthal integral at 7.2 µm for
  95 biases from 16.5 to 40 mT in `figure5_controls.csv`. The first-return
  control follows the lower NV frequency. The frozen control retains
  all reflections and holds the lower circular transition at its frequency
  at 16.5 mT (about 2.408 GHz). `figure5_roots.csv` gives zeros refined
  with the full solver and the minimum of the lower NV zero contour.
  Of the three curves in panel (c), only the full cavity with frequency
  tracking gives two crossings, near 23.65 and 34.51 mT.
- `single_wall.py` writes `single_wall.csv`. The upper and lower films are
  evaluated separately at 1.5 µm from the pair, each with its own substrate.
  A half-turn about the spin separation interchanges the walls and reverses
  both moments, so the two rates coincide. Their sum gives the independent
  walls in Fig. 5(b,c) when evaluated at the same separation and frequency.
  The script checks one spatial zero from 1.5 to 12 µm at each sampled bias
  and refines the field crossings. Rows marked `root` use both directions of
  propagation for each wall with 28 radial nodes per interval and 192 azimuths.
  At 7.00 µm the lower circular polarization at the unrounded initial frequency
  (2.40758830213 GHz) gives zeros at 19.69 and 24.08 mT. A supplementary
  test at 7.006 µm follows the lower NV transition and finds three crossings
  (19.86, 23.24 and 27.25 mT). Neither test uses the 7.2 µm cut in Fig. 5.
- `extra_checks.py` writes `extra_checks.csv` for two separate comparisons
  at 7.2 µm. A circular probe fixed at 1.90 GHz with the polarization
  of the lower NV transition gives zeros at 22.04 and 34.36 mT. This
  additional control is not plotted. For the bias-dependent lower NV
  transition at 28.5 mT, the cavity correction to the linewidth difference
  is −4.33 µHz. Its magnitude is about 0.26% of the mean lifetime-limited
  linewidth, including free-space decay.
- `sensitivity.py` generates `sensitivity.csv`. The distance column gives the first zero as separation increases from 1.5 µm. For local films, reducing
  both conductivities by 10% moves the minimum zero distance from 7.08 to
  7.27 µm. The correction stays positive at sampled biases at 7.2 µm and
  crosses zero twice at 7.4 µm. Increasing α from 0.064 to 0.0704 at
  reference conductivities moves the minimum to 7.198 µm. At 7.2 µm the negative interval then spans about 1.4 mT. The separate
  dipole-exchange calculation uses 8.2 pJ/m, reference conductivities
  and either free or fully pinned surfaces. It samples 13 biases per
  boundary condition at 7.2 µm. For free surfaces it also reports the
  residuals on a finer grid at the two zeros. All pinned samples are
  positive. Blank distances indicate that only the 7.2 µm pair was tested.

The two quadrature implementations share a film reflection solver. These
tests assess numerical convergence and model sensitivity. Sign maps
interpolate finite samples and do not imply a universal number of zeros.
