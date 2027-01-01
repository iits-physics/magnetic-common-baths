"""Fixed-frequency control and lifetime-limited linewidth check at 7.2 um.

The 1.90 GHz control keeps the lower NV circular polarization throughout.
The linewidth comparison uses the bias-dependent lower NV transition.
C is the scattering contribution to cross decay divided by 2 pi, in microhertz.
"""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nv_following"))
import circular_response as cr

DISTANCE = 7.2
FIXED_HZ = 1.90e9
SCAN = (20, 120)
FINE = (32, 192)


def correction(bias, frequency=FIXED_HZ, grid=FINE):
    g = cr.response_tensor(bias, frequency, DISTANCE, *grid)
    return 1e3 * cr.projected_rates(g, -1)[0]


def linewidths(bias, grid):
    frequency, m = cr.branch(bias, -1)
    c = correction(bias, frequency, grid)
    local = cr.response_tensor(bias, frequency, 0., *grid)
    k = 2*np.pi*frequency/cr.mx.c
    # Include the coincident vacuum contribution in the mean, but not in C.
    vacuum = np.vdot(m, m).real * k**3/(6*np.pi)
    mean = 2e3 * cr.mx.HERTZ * (np.vdot(m, local @ m).imag + vacuum)
    return np.array([c, 2*c, mean, 100*abs(2*c)/(1e3*mean)])


def main():
    fields = np.arange(16.5, 40.01, .5)
    scan = np.array([correction(b, grid=SCAN) for b in fields])
    indices = np.flatnonzero(scan[:-1]*scan[1:] < 0)
    roots = [brentq(correction, fields[i], fields[i+1], xtol=1e-8) for i in indices]
    np.testing.assert_allclose(roots, [22.04332, 34.36061], rtol=0, atol=2e-5)
    np.testing.assert_allclose(scan[[0, 24, -1]], [4.67954, -1.04636, 1.87419],
                               atol=2e-5, rtol=0)
    # Test the roots on a finer grid than the one used for the search.
    residuals = [correction(b, grid=(36, 256)) for b in roots]
    np.testing.assert_allclose(residuals, 0, atol=1e-5)
    values = linewidths(28.5, FINE)
    np.testing.assert_allclose(values, linewidths(28.5, (36, 256)), rtol=0, atol=1e-5)
    np.testing.assert_allclose(values, [-2.16428, -4.32856, 1.681264, .25746],
                               atol=1e-5, rtol=0)
    with (HERE / "extra_checks.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["case", "B_mT", "frequency_GHz", "rho_um", "C_uHz",
                         "linewidth_difference_sc_uHz", "mean_FWHM_mHz",
                         "abs_sc_over_mean_percent"])
        for b, c in zip(fields, scan):
            writer.writerow(["fixed", b, FIXED_HZ/1e9, DISTANCE, c, 2*c, "", ""])
        for b, c in zip(roots, residuals):
            writer.writerow(["fixed_root_check", b, FIXED_HZ/1e9, DISTANCE, c, 2*c, "", ""])
        writer.writerow(["lower_NV", 28.5, cr.branch(28.5, -1)[0]/1e9, DISTANCE, *values])
    print("1.90 GHz zeros (mT)", roots, "refined residuals (uHz)", residuals)
    print("Lower NV at 28.5 mT: C (uHz), 2C (uHz), mean (mHz), |2C|/mean (%)", *values)


if __name__ == "__main__":
    main()
