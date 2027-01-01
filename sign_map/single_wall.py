"""First spatial zero of the single-wall cross-decay correction.

Keep one 200 nm film and its substrate at 1.5 um from the pair. The two
orientations of this wall are solved separately. A pi rotation about x
interchanges them and changes the lower circular moment only by a sign.
Both isolated walls therefore have the same projected correction. Their
sum is the independent-wall control, not the full two-wall cavity.
"""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nv_following"))
import circular_response as cr

INITIAL = cr.branch(16.5, -1)[0]
FIELDS = np.arange(16.5, 40.01, .5)
RHO = np.linspace(1.5, 12., 351)
SEARCH = (16, 112)
CHECK = (28, 192)


def profile(bias, frequency, distance, grid):
    """Single returns, top and bottom separately. C in microhertz."""
    mesh, mu, match, a = cr.local_solver(frequency)
    q, kz, w, phi = mesh(*grid)
    top, bottom = match(q, kz, mu(bias, phi, "tensor"))
    z, radial = kz[:, None], q[:, None]
    u, v = np.sin(phi), np.cos(phi)

    def kernel(wall, k):
        # A source y - i z launches a wave towards the wall with k_z L = k.
        source = np.stack([-k*u - 1j*radial, k*v], axis=-1)
        reflected = (wall @ source[..., None])[..., 0]
        receiver = ((k*u + 1j*radial)*reflected[..., 0]
                    - a*a/k*v*reflected[..., 1])
        return (np.exp(1j*z)*(w/q**2)[:, None]*receiver).imag

    # Reflection x -> -x preserves the axial bias and negates the moment.
    # Thus K_AB = K_BA and the odd part of the lateral phase vanishes.
    kx = (radial*v).ravel()
    phases = np.cos(np.outer(kx, np.atleast_1d(distance)*1e-6/cr.mx.GAP))
    terms = np.array([kernel(top, z), kernel(bottom, -z)]).reshape(2, -1)
    scale = 2e6*cr.mx.HERTZ/(4*np.pi*len(phi)*cr.mx.GAP**3)
    values = scale*(terms @ phases)
    np.testing.assert_allclose(values[0], values[1], rtol=1e-9, atol=1e-7)
    return values


def direct(bias, frequency, distance):
    """Check the roots with both propagation directions and one wall removed."""
    mesh, mu, match, _ = cr.local_solver(frequency)
    q, kz, _, phi = mesh(*CHECK)
    top, bottom = match(q, kz, mu(bias, phi, "tensor"))
    blank = np.zeros_like(top)
    m = cr.branch(bias, -1)[1]
    values = []
    for pair in ((top, blank), (blank, bottom)):
        def projected(r):
            g = cr.response_tensor(bias, frequency, r, *CHECK, reflection=lambda *args: pair)
            return np.vdot(m, g @ m)
        ab, ba = projected(distance), projected(-distance)
        rate = 2e6*cr.mx.HERTZ*(ab - ba.conjugate())/(2j)
        np.testing.assert_allclose(rate, 0., atol=1e-6)
        values.append(rate.real)
    return values


def case(label, distance, frequency, expected):
    rows = []

    def sample(b, check=False):
        f = frequency(b)
        vals = profile(b, f, np.r_[RHO, distance], CHECK if check else SEARCH)
        roots = CubicSpline(RHO, vals[0, :-1]).roots(extrapolate=False)
        if len(roots) != 1 or vals[0, 0] <= 0:
            raise AssertionError(f"Unexpected spatial zeros at {b} mT: {roots}")
        if check:
            np.testing.assert_allclose(roots[0], distance, rtol=0, atol=2e-6)
            rates = direct(b, f, distance)
            np.testing.assert_allclose(rates, vals[:, -1], rtol=0, atol=1e-7)
        else:
            rates = vals[:, -1]
        rows.append([label, "root" if check else "scan", b, f/1e9, distance,
                     *rates, sum(rates), roots[0]])
        return rates[0]

    values = np.array([sample(b) for b in FIELDS])
    brackets = np.flatnonzero(values[1:]*values[:-1] < 0)
    zeros = [brentq(lambda b: profile(b, frequency(b), distance, SEARCH)[0, 0],
                    FIELDS[i], FIELDS[i+1], xtol=1e-8) for i in brackets]
    np.testing.assert_allclose(zeros, expected, rtol=0, atol=2e-5)
    for b in zeros:
        sample(b, check=True)
    print(label, "bias zeros (mT)", zeros, flush=True)
    return rows


def main():
    rows = case("fixed_initial", 7., lambda b: INITIAL, [19.69155, 24.08044])
    rows += case("tracking_lower_NV", 7.006, lambda b: cr.branch(b, -1)[0],
                 [19.86311, 23.24475, 27.25311])
    with (HERE / "single_wall.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["case", "sample", "B_mT", "frequency_GHz", "rho_um",
                         "top_uHz", "bottom_uHz", "independent_sum_uHz", "first_zero_um"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
