"""Lower NV transition at 7.2 micrometres, exchange, conductivity and damping controls."""
from functools import partial
import csv

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from scan import X, cr, row
from exchange_walls import film_walls


def exchange(bias, boundary, order=16, nphi=96):
    frequency, _ = cr.branch(bias, -1)
    walls = partial(film_walls, boundary=boundary, stiffness=8.2e-12)
    response = cr.response_tensor(bias, frequency, 7.2, order, nphi, reflection=walls)
    return cr.projected_rates(response, -1)[0]


def check_exchange(writer):
    fields = np.linspace(16.5, 40., 13)
    for boundary in ("free", "pinned"):
        values = [exchange(b, boundary) for b in fields]
        for b, v in zip(fields, values):
            writer.writerow([boundary, 1., .064, b, v, "", "sample"])
        zeros = []
        for a, b, u, v in zip(fields, fields[1:], values, values[1:]):
            if u*v < 0:
                root = brentq(exchange, a, b, args=(boundary,), xtol=1e-7)
                residual = exchange(root, boundary, 26, 160)
                writer.writerow([boundary, 1., .064, root, residual, "", "refined residual"])
                np.testing.assert_allclose(residual, 0, atol=1e-7)
                zeros.append(root)
        print(boundary, "minimum sampled C (mHz)", min(values), "zeros (mT)", zeros, flush=True)
        if boundary == "free":
            np.testing.assert_allclose(zeros, [23.93, 34.40], atol=.005)
        elif min(values) <= 0:
            raise AssertionError("Nonpositive sampled pinned value")


def check_local_films(writer):
    fields = np.arange(16.5, 40.01, .5)
    for sigma, alpha, expected in ((1., .064, 7.082), (.9, .064, 7.269), (1., .0704, 7.198)):
        distances, at_72, at_74 = [], [], []
        for b in fields:
            correction = row(b, -1, sigma=sigma, alpha=alpha)[1]
            spline = CubicSpline(X, correction)
            distance = min(spline.roots(extrapolate=False)) * 3
            distances.append(distance)
            at_72.append(float(spline(7.2/3)))
            at_74.append(float(spline(7.4/3)))
            writer.writerow(["local", sigma, alpha, b, at_72[-1], distance, "sample"])
        curve = CubicSpline(fields, distances)
        minimum, = curve.derivative().roots(extrapolate=False)
        width_roots = CubicSpline(fields, at_74).roots(extrapolate=False)
        print("alpha", alpha, "sigma ratio", sigma, "minimum distance (um)", curve(minimum),
              "at (mT)", minimum, "zeros at 7.4 um (mT)", width_roots, flush=True)
        np.testing.assert_allclose(curve(minimum), expected, atol=.0005)
        if alpha == .0704:
            low, high = CubicSpline(fields, at_72).roots(extrapolate=False)
            print("Width of the negative interval at 7.2 um (mT)", high-low)
            np.testing.assert_allclose(high-low, 1.4, atol=.05)
        if sigma == .9 and (min(at_72) <= 0 or len(width_roots) != 2):
            raise AssertionError("Unexpected conductivity response")


if __name__ == "__main__":
    with open("sensitivity.csv", "w", newline="") as output:
        table = csv.writer(output, lineterminator="\n")
        table.writerow(["film", "sigma_ratio", "alpha", "B_mT", "C_7p2_mHz", "rho_c_um", "evaluation"])
        check_exchange(table)
        check_local_films(table)
