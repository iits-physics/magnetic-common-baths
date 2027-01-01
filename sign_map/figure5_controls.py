"""Recompute Fig. 5(c) and check the zero contours with the full azimuthal solver.

The observable is the scattering correction to cross decay divided by 2 pi,
in mHz. The spin separation is parallel to the magnetization. The two
controls independently omit inter-wall returns or the NV frequency shift.
The frozen frequency is the unrounded lower NV frequency at 16.5 mT.
"""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "referee_checks"))
from returns import SCALE, cr, responses

FIELDS = np.arange(16.5, 40.01, 0.25)
FROZEN_HZ, M = cr.branch(FIELDS[0], -1)
GRID = (24, 144)
FINE = (32, 192)
DISTANCE = 7.2


def circular(bias, distance, grid, frozen=False):
    freq = FROZEN_HZ if frozen else cr.branch(bias, -1)[0]
    g = cr.response_tensor(bias, freq, distance, *grid)
    return SCALE * np.vdot(M, g @ M).imag


def controls(bias, grid):
    freq, _ = cr.branch(bias, -1)
    first, full = SCALE * (M.conj() @ responses(bias, freq, DISTANCE, grid) @ M).imag
    return full, first, circular(bias, DISTANCE, grid, frozen=True)


def distance_zero(bias, zz=False):
    def value(distance):
        if zz:
            g = cr.response_tensor(bias, cr.ZERO_FIELD_HZ, distance, *FINE)
            return SCALE * g[1, 1].imag
        return circular(bias, distance, FINE)

    return brentq(value, 4., 9., xtol=1e-7)


def write(name, columns, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def check_projection():
    freq, _ = cr.branch(28.5, -1)
    g = cr.response_tensor(28.5, freq, DISTANCE, *FINE)
    terms = SCALE * np.array([g[0, 0], g[1, 1], -1j * (g[0, 1] - g[1, 0])]).imag
    np.testing.assert_allclose(terms, [.038007, -.042934, .002763], atol=5e-7, rtol=0)
    np.testing.assert_allclose(terms.sum(), cr.projected_rates(g, -1)[0], atol=1e-13, rtol=0)
    print("28.5 mT, lower NV, 7.2 um (mHz): yy, zz, off-diagonal, total",
          *terms, terms.sum(), flush=True)


def main():
    check_projection()
    y = np.array([controls(b, GRID) for b in FIELDS])
    np.testing.assert_allclose(y[0, 0], y[0, 2], atol=1e-13, rtol=0)
    np.testing.assert_allclose(y[[0, 48, -1], 0], [.014914, -.002164, .004654],
                               atol=5e-7, rtol=0)
    print("Initial frequency (GHz)", FROZEN_HZ / 1e9, flush=True)
    write("figure5_controls.csv", ["B_mT", "full_mHz", "first_mHz", "frozen_mHz"],
          np.column_stack((FIELDS, y)))
    fine = np.array([controls(b, FINE) for b in FIELDS[[0, 48, -1]]])
    error = np.max(np.abs(fine - y[[0, 48, -1]]))
    print("Grid change at 16.5, 28.5 and 40 mT (max abs mHz)", error, flush=True)
    np.testing.assert_allclose(error, 0., atol=1e-7)
    roots = []
    for i, (name, expected) in enumerate([("full", [23.65199, 34.50710]),
                                          ("first", [36.18628]),
                                          ("frozen", [25.90126])]):
        indices = np.flatnonzero(y[:-1, i] * y[1:, i] < 0)
        fields = [brentq(lambda b: controls(b, FINE)[i], FIELDS[j], FIELDS[j+1],
                         xtol=1e-7) for j in indices]
        np.testing.assert_allclose(fields, expected, atol=2e-5, rtol=0)
        roots.extend(("NV_lower_" + name, b, DISTANCE) for b in fields)
    for zz, name, expected in [(True, "zz_full", [6.70768, 4.72627]),
                                (False, "NV_lower_full", [8.33617, 7.45827])]:
        endpoints = [distance_zero(b, zz) for b in FIELDS[[0, -1]]]
        np.testing.assert_allclose(endpoints, expected, atol=2e-5, rtol=0)
        roots.extend((name, b, d) for b, d in zip(FIELDS[[0, -1]], endpoints))
    minimum = minimize_scalar(distance_zero, bounds=(16.5, 40.), method="bounded",
                              options={"xatol": 1e-4})
    if not minimum.success:
        raise RuntimeError(minimum.message)
    np.testing.assert_allclose(minimum.x, 28.4846, atol=0.001, rtol=0)
    np.testing.assert_allclose(minimum.fun, 7.08197, atol=2e-5, rtol=0)
    roots.append(("NV_lower_full_minimum", minimum.x, minimum.fun))
    write("figure5_roots.csv", ["case", "B_mT", "rho_um"], roots)
    for name, b, d in roots:
        print(name, b, d)


if __name__ == "__main__":
    main()
