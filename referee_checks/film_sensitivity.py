"""Check how magnetic damping and electrical screening affect a single spin pair.

The local Polder solver is used throughout. By default, alpha is varied at fixed
reference conductivity, or both conductivities are zero at fixed reference alpha.
Use --combined to also vary damping and both conductivities together at 3 um.
Widths and splittings include free space at 3 um. Zeros at 6 um refer only to
the cavity correction to cross decay. Rates are divided by 2 pi and given in mHz.
"""
import argparse
from functools import partial

import numpy as np
from scipy.optimize import brentq

from mode_ratio import cr, spectrum

PROBES = (("zz", 0), ("NV+", 1), ("NV-", -1))
BIASES = (16.5, 40.)
COARSE = (24, 96)
INTERMEDIATE = (36, 192)
FINE = (48, 384)


def walls(q, kz, phi, bias, frequency, *, alpha, sigma):
    """Use a private solver instance for each frequency and material choice."""
    _, permeability, match, _ = cr.local_solver(frequency, sigma=sigma)
    # local_solver loads a fresh module, so this does not modify compare_maxwell.
    permeability.__globals__["ALPHA"] = alpha
    return match(q, kz, permeability(bias, phi, "tensor"))


def cross6(bias, branch, alpha, grid):
    frequency, moment = cr.branch(bias, branch) if branch else (2.87e9, np.array([0., 1.]))
    reflection = partial(walls, alpha=alpha, sigma=cr.mx.CONDUCTIVITY)
    green = cr.response_tensor(bias, frequency, 6., *grid, reflection=reflection)
    return 2e3 * cr.mx.HERTZ * np.vdot(moment, green @ moment).imag


def check_endpoints(alpha, sigma, first_grid=COARSE):
    """Compare widths, splittings and local and cross decay on both grids."""
    reflection = partial(walls, alpha=alpha, sigma=sigma)
    print(f"3 um, alpha={alpha}, conductivity={sigma:g} S/m, grids={first_grid}, {FINE}")
    print("probe B_mT local_mHz cross_mHz splitting_mHz splitting/mean_width")
    changes = []
    for label, branch in PROBES:
        endpoints = []
        for bias in BIASES:
            coarse, fine = (spectrum(branch, bias, *g, reflection) for g in (first_grid, FINE))
            np.testing.assert_allclose(coarse, fine, atol=3e-4, rtol=0)
            local, plus, minus, splitting, ratio = fine
            cross = (plus - minus) / 2
            endpoints.append([local, cross, splitting, ratio])
            print(label, bias, *(f"{v:.8f}" for v in endpoints[-1]), flush=True)
        low, high = np.array(endpoints)
        if not (low[0] > high[0] > 0 and low[1] > high[1] > 0):
            raise ValueError(f"Expected decreasing local and cross decay for {label}")
        if not (0 < low[2] < high[2] and 0 < low[3] < high[3]):
            raise ValueError(f"Expected increasing splitting and splitting/mean width for {label}")
        # The linewidth difference is twice the cross decay at both biases.
        changes.append(100 * (high[1:3] / low[1:3] - 1))
    return np.array(changes)


def check_zeros(grid):
    # A bracketed zero does not imply uniqueness on the entire bias interval.
    fixed = brentq(lambda b: cross6(b, 0, .030, grid), 17., 18., xtol=1e-7)
    upper = brentq(lambda b: cross6(b, 1, .0216, grid), 38., 39., xtol=1e-7)
    threshold = brentq(lambda a: cross6(40., 1, a, grid), .020, .030, xtol=1e-10)
    print(f"6 um, grid={grid}, zz zero (.030)={fixed:.7f} mT, "
          f"NV+ zero (.0216)={upper:.7f} mT, NV+ zero (40 mT) alpha={threshold:.9f}",
          flush=True)
    np.testing.assert_allclose([fixed, upper], [17.54012, 38.74162], atol=1e-4, rtol=0)
    np.testing.assert_allclose(threshold, .02312244, atol=1e-7, rtol=0)


def check_nv_signs():
    biases = np.arange(16.5, 40.25, .5)
    for label, branch in PROBES[1:]:
        scan = np.array([cross6(b, branch, .030, COARSE) for b in biases])
        if not np.all(scan > 0):
            raise ValueError(f"Expected positive {label} correction at sampled biases")
        i = np.argmin(scan)
        fine = cross6(biases[i], branch, .030, FINE)
        np.testing.assert_allclose(fine, scan[i], atol=1e-4, rtol=0)
        print(f"6 um, alpha=.030, {label} minimum on {len(scan)} sampled biases "
              f"at {biases[i]} mT: {scan[i]:.8f} mHz (refined: {fine:.8f} mHz)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined", action="store_true",
                        help="also test lower damping with increased film and substrate conductivities")
    args = parser.parse_args()
    changes = check_endpoints(.030, cr.mx.CONDUCTIVITY)
    print("Percent changes (linewidth difference, frequency difference), zz, NV+, NV-")
    print(changes, flush=True)
    np.testing.assert_allclose(changes, [[-41.87, 76.45], [-60.92, 44.08],
                                         [-21.97, 69.49]], atol=.005, rtol=0)
    # Refine the first grid for the smaller damping and narrower magnetic resonances.
    check_endpoints(.0216, cr.mx.CONDUCTIVITY, INTERMEDIATE)
    check_endpoints(cr.mx.ALPHA, 0.)
    for grid in (COARSE, FINE):
        check_zeros(grid)
    check_nv_signs()
    if args.combined:
        for alpha, factor in ((.030, 2), (.030, 3), (.0216, 3)):
            check_endpoints(alpha, factor * cr.mx.CONDUCTIVITY, INTERMEDIATE)


if __name__ == "__main__":
    main()
