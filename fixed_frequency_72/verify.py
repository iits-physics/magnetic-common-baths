"""Full-azimuth checks for the 7.2 um pair with a y - i z transition moment.

Run python3 -B verify.py. This script does not read or interpolate the maps.
It writes verify.csv next to the script after all assertions pass.
"""
import csv
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq, root

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nv_following"))
import circular_response as cr

SEARCH = (16, 112)
CHECK = (26, 160)
H = 0.01  # central-difference half-step in mT


def lower_nv(b):
    return cr.branch(b, -1)[0] / 1e9


@lru_cache(maxsize=256)
def correction(b, f, ratio=1., grid=SEARCH):
    """C in microhertz, with field in mT and frequency in GHz."""
    frequency = f * 1e9
    reflection = None
    if ratio != 1.:
        # Scale the conductivities of both film and substrate together.
        _, mu, match, _ = cr.local_solver(frequency, cr.mx.CONDUCTIVITY * ratio)

        def reflection(q, kz, phi, bias, frequency_hz):
            return match(q, kz, mu(bias, phi, "tensor"))

    g = cr.response_tensor(b, frequency, 7.2, *grid, reflection=reflection)
    return 1e3 * cr.projected_rates(g, -1)[0]


def tangent_residual(x, grid=SEARCH):
    b, f = x
    left, mid, right = (correction(b + h, f, grid=grid) for h in (-H, 0., H))
    return mid, (right - left) / (2 * H)


def main():
    rows = []

    def record(name, b, f, target=0., ratio=1.):
        c = correction(b, f, ratio, CHECK)
        np.testing.assert_allclose(c, target, rtol=0, atol=1e-5)
        rows.append([name, b, f, ratio, c])
        print(name, b, f, ratio, c, flush=True)

    # Lower edge: a minimum touches zero. Upper edge: an ordinary crossing
    # passes through the right endpoint of the finite field sweep.
    sol = root(tangent_residual, [25., 1.78], options={"eps": 1e-10})
    if not sol.success:
        raise RuntimeError(sol.message)
    b, f = sol.x
    np.testing.assert_allclose(b, 25.22986, rtol=0, atol=2e-4)
    np.testing.assert_allclose(f, 1.775069, rtol=0, atol=2e-6)
    np.testing.assert_allclose(tangent_residual(sol.x, CHECK), 0, atol=1e-5)
    c = lambda db, df: correction(b + db, f + df, grid=CHECK)
    curvature = (c(H, 0) - 2*c(0, 0) + c(-H, 0)) / H**2
    slope = (c(0, .0001) - c(0, -.0001)) / .0002
    if curvature <= 0 or slope >= 0:
        raise AssertionError("Unexpected local shape at the lower edge")
    print("C_BB (uHz/mT^2), C_f (uHz/GHz)", curvature, slope)
    record("lower_edge_tangency", b, f)
    upper = brentq(lambda freq: correction(40., freq), 2., 2.1)
    np.testing.assert_allclose(upper, 2.021866, rtol=0, atol=2e-6)
    if not (correction(40.-H, upper) < 0 < correction(40.+H, upper)):
        raise AssertionError("Expected an upward crossing at the end of the sweep")
    record("upper_edge_endpoint", 40., upper)

    initial = lower_nv(16.5)
    for case, frequency, intervals, expected in (
        ("tracking_NV", lower_nv, [(21., 26.), (32., 37.)], [23.65199, 34.50710]),
        ("initial_fixed", lambda b: initial, [(22., 30.), (50., 60.)], [25.90126, 55.25356]),
    ):
        for (a, z), target in zip(intervals, expected):
            field = brentq(lambda x: correction(x, frequency(x)), a, z, xtol=1e-8)
            np.testing.assert_allclose(field, target, rtol=0, atol=2e-5)
            record(case, field, frequency(field))

    # Hold the probe frequency and magnetic response fixed within each pair
    # of tests. Change sigma to match sigma*f at the other reference frequency.
    for f, reference, matched in ((1.90, 1.874193, -6.985979),
                                  (initial, -3.699758, 4.537907)):
        record("reference", 40., f, reference)
        other = initial if f == 1.90 else 1.90
        record("matched_sigma_f", 40., f, matched, other/f)

    with (HERE / "verify.csv").open("w", newline="") as output:
        table = csv.writer(output, lineterminator="\n")
        table.writerow(["case", "B_mT", "frequency_GHz", "sigma_ratio", "C_check_uHz"])
        table.writerows(rows)


if __name__ == "__main__":
    main()
