# Scalar reference calculations

This directory contains the scalar checks for O. J. Kwon, *Magnetic-field control of collective decay and coherent exchange in ferromagnetic planar cavities*. The paper uses a gyrotropic Polder tensor for its main results. For Figures 1–4 see [the tensor calculation guide](../tensor/README.md).

## Validation

From this directory, with the dependencies in `requirements.txt` installed, run

```sh
python3 reproduce_figures.py --validate --validation-json validation_results.json --outdir figures
```

The command checks the four archived CSV files against fresh calculations and writes the diagnostics and scalar plots. Use `--recompute` only to replace the CSV files.

- Appendix B compares the static integral with an image series for a constant reflection coefficient. See `data_figA1.csv`.
- Appendix C compares grid sizes and checks the propagating-wave contribution for the scalar model. See `validation_results.json`.
- `data_fig3.csv` and `data_fig4.csv` contain the scalar distance and bias scans. The scalar exchange coefficient must be doubled to give the signed frequency difference.
- `data_figA2.csv` is a historical transverse TE average. The full circular NV response is calculated in `nv_following/`.

The plot filenames retain the numbering of the earlier scalar calculation. The `--report` option gives the ratio of the cavity-induced linewidth difference to the local decay correction in that model.
