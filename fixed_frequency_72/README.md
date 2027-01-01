# Fixed frequency and the lower NV trajectory at 7.2 µm

[PDF map](frequency_window.pdf) · [Full-azimuth checks](verify.csv)

![Sign map with the lower NV trajectory and extended fixed-frequency sweeps](frequency_window.png)

The two spins are separated along the magnetization in the midplane of a 3 µm gap. The calculation uses the local reference films and the lower circular polarization y − iz. C is the cavity correction to cross decay divided by 2π, in µHz. The fixed circular probe differs from the surface-normal reference probe in Fig. 5(a).

Vertical cuts in panel (a) hold the frequency fixed. Two sign changes lie strictly inside 16.5–40 mT for the window bounded by 1.775069 and 2.021866 GHz. At the lower edge C touches zero near 25.23 mT. At the upper edge the second zero is at 40 mT. The bounds describe the window found in the numerical scan.

The purple line follows the lower NV transition. It crosses C = 0 at (23.65 mT, 2.207 GHz) and (34.51 mT, 1.903 GHz). Its first intersection lies outside the fixed-frequency window because the frequency changes during this sweep. Panel (b) extends the field to 60 mT. The 1.90 GHz cut crosses at 22.04 and 34.36 mT. Holding the initial NV frequency fixed gives 25.90 and 55.25 mT. Calculations use 2.40758830213 GHz before rounding to 2.408 GHz.

## Reproduction

Keep the sibling solver folders in place. From this directory, run the checks and redraw the map from the archived sweeps with Python 3, NumPy, SciPy and Matplotlib.

```sh
python3 -B verify.py
python3 -B plot.py
```

To regenerate all tables and both map formats, run the following in a writable copy. These commands replace the archived outputs.

```sh
python3 -B sweep.py
python3 -B analyse.py
python3 -B screening.py
python3 -B decomposition.py > decomposition.csv
python3 -B extend.py
python3 -B verify.py
python3 -B plot.py
```

- `sweep.csv` samples 89 frequencies from 1.65 to 2.50 GHz at 48 biases using angular symmetry. The multiple-reflection contribution is the full response minus the first return from each wall. `extension.csv` contains the two extended cuts.
- `bounds.csv` solves C = ∂C/∂B = 0 at the lower edge and C(40 mT) = 0 at the upper edge at three integration resolutions. `examples.csv` distinguishes the initial NV frequency from exactly 2.408 GHz. `controls.csv` varies the Polder and propagation frequencies separately as a diagnostic.
- `screening.csv` scales both conductivities to match σf at the other frequency. At the initial frequency and 40 mT, a factor of 0.78917 changes C from −3.70 to +4.54 µHz. Matching this term leaves the frequency dependence of the magnetic response intact. `decomposition.csv` separates first returns, multiple reflections and polarization components.
- `verify.csv` checks the edges, tracked and fixed zeros and conductivity controls by full-azimuth integration using the same material model. The plot interpolates the sweeps. The checked roots come from direct integration.
