"""Compare isolated-wall and full cavity responses for a parallel spin pair.

Use the full film/substrate reflection matrix at each wall. Setting the other
wall's reflection matrix to zero removes every path involving both walls.
Add the two one-wall scattering tensors BEFORE projecting onto a transition.
Only their sum, like the full cavity, has the required inversion symmetry.
The remainder is defined by subtraction, without a round-trip series.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nv_following"))
import circular_response as cr

SCALE = 2e3 * cr.mx.HERTZ  # cross decay divided by 2 pi, in mHz
BIASES = (16.5, 40.)


def responses(bias, frequency, distance, grid, *, alpha=cr.mx.ALPHA, sigma=cr.mx.CONDUCTIVITY):
    """Return the first-return sum and full scattering tensor (no vacuum term)."""
    mesh, permeability, match, _ = cr.local_solver(frequency, sigma=sigma)
    # Each call loads a private solver. The conductivity applies to film and substrate.
    permeability.__globals__["ALPHA"] = alpha
    q, kz, _, phi = mesh(*grid)
    top, bottom = match(q, kz, permeability(bias, phi, "tensor"))
    zero = np.zeros_like(top)

    def green(upper, lower):
        return cr.response_tensor(bias, frequency, distance, *grid,
                                  reflection=lambda *args: (upper, lower))

    return np.stack([green(top, zero) + green(zero, bottom), green(top, bottom)])


def differences(bias, branch, grid, **material):
    """Rows: first returns, full. Columns: FWHM and frequency differences (mHz)."""
    frequency, m = (cr.branch(bias, branch) if branch else
                    (cr.ZERO_FIELD_HZ, np.array([0., 1.])))
    total = responses(bias, frequency, 3., grid, **material) + cr.free_green(frequency, 3.)
    z = SCALE * (m.conj() @ total @ m)
    return np.column_stack((2 * z.imag, -z.real))


def check(grid):
    print("Grid", grid, "3 um: changes from 16.5 to 40 mT (mHz)")
    print("probe   first_width first_frequency full_width full_frequency")
    changes = []
    for name, branch in (("zz", 0), ("NV+", 1), ("NV-", -1)):
        low, high = (differences(b, branch, grid) for b in BIASES)
        changes.append((high - low).ravel())
        print(name, *changes[-1], flush=True)
    np.testing.assert_allclose(changes, [[.022, .513, -.512, .541],
                                         [-.742, .863, -.844, .713],
                                         [-.337, 1.096, -.545, 1.112]], atol=.0005, rtol=0)

    print("3 um: changes in linewidth difference (mHz), first returns and full cavity")
    controls = []
    for name, branch, material in (
        ("zz, double conductivity", 0, dict(sigma=2 * cr.mx.CONDUCTIVITY)),
        ("NV-, alpha=0.0216", -1, dict(alpha=.0216)),
    ):
        low, high = (differences(b, branch, grid, **material) for b in BIASES)
        controls.append((high - low)[:, 0])
        print(name, *controls[-1], flush=True)
    np.testing.assert_allclose(controls, [[-.136, -.618], [.084, -.101]], atol=.0005, rtol=0)

    def cross(b):
        g = cr.response_tensor(b, cr.ZERO_FIELD_HZ, 6., *grid)
        return SCALE * g[1, 1].imag

    root = brentq(cross, 19., 20., xtol=1e-8)
    print("6 um: B_mT first_zz later_zz full_zz (cross-decay correction in mHz)")
    rows = []
    for bias in (BIASES[0], root, BIASES[1]):
        first, full = responses(bias, cr.ZERO_FIELD_HZ, 6., grid)
        row = SCALE * np.array([first[1, 1], full[1, 1] - first[1, 1], full[1, 1]]).imag
        rows.append(row)
        print(bias, *row, flush=True)
    np.testing.assert_allclose(root, 19.66686, atol=1e-5, rtol=0)
    np.testing.assert_allclose(rows, [[-.09069, .11068, .01999],
                                      [-.07698, .07698, 0.],
                                      [-.05367, .00510, -.04856]], atol=5e-6, rtol=0)

    # Use the full tensor at 40 mT above, keeping 2.87 GHz for both helicities.
    yy, zz = SCALE * full.diagonal().imag
    odd = SCALE * (full[0, 1] - full[1, 0]).real
    plus, minus = (cr.projected_rates(full, s)[0] for s in (1, -1))
    np.testing.assert_allclose([plus, minus], [yy + zz + odd, yy + zz - odd],
                               atol=1e-12, rtol=0)
    terms = [yy, zz, odd, plus, minus]
    print("6 um, 40 mT, 2.87 GHz: yy zz helicity-odd circular+ circular- (mHz)")
    print(*terms)
    np.testing.assert_allclose(terms, [.07121, -.04856, -.00819, .01446, .03083],
                               atol=5e-6, rtol=0)
    return np.r_[np.ravel(changes), np.ravel(controls), np.ravel(rows), terms]


if __name__ == "__main__":
    coarse, fine = (check(grid) for grid in ((26, 144), (36, 192)))
    np.testing.assert_allclose(coarse, fine, atol=1e-6, rtol=0)
    print("Maximum grid difference (mHz):", np.max(np.abs(coarse - fine)))
