"""Isotropic loss control at 2.87 GHz and 3 µm. Rates are in mHz per pair."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import j0

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nv_following"))
from circular_response import mx


def scan(bias, order, matched):
    q, kz, weights, _ = mx.grid(order, 1)
    h = np.atleast_1d(bias)[:, None]*.001*28e9/mx.FREQUENCY
    m = mx.MS*28e9/mx.FREQUENCY
    k = np.sqrt(h*(h+m))
    # Frequencies are normalized by the probe frequency. Only the linear
    # loss coefficient of the scalar denominator changes in this control.
    width = 2*h+m if matched else 2*k
    mu = 1+m*(k-1j*mx.ALPHA)/(k*k-1-mx.ALPHA**2-1j*mx.ALPHA*width)
    pf = np.sqrt(mx.A**2*mx.EPS*mu-q*q)
    ps = np.sqrt(mx.A**2*mx.EPS-q*q+0j)
    r01 = (mu*kz-pf)/(mu*kz+pf)
    r12 = (pf-mu*ps)/(pf+mu*ps)
    z = r12*np.exp(2j*pf*mx.THICKNESS/mx.GAP)
    R = np.exp(1j*kz)*(r01+z)/(1+r01*z)
    G = (2*R/(1-R))@(weights*j0(q))
    return 2e3*mx.HERTZ*G.imag/(4*np.pi*mx.GAP**3)


if __name__ == "__main__":
    bias = np.linspace(3, 70, 1341)
    for matched in (False, True):
        def rate(b):
            return scan(b, 48, matched)[0]
        gamma = scan(bias, 48, matched)
        error = max(abs(scan(bias, 36, matched)-gamma))
        idx = np.argmin(gamma)
        minimum = minimize_scalar(rate, bounds=(bias[idx-1], bias[idx+1]), method="bounded")
        edges = np.flatnonzero(gamma[:-1]*gamma[1:] < 0)
        roots = [brentq(rate, bias[i], bias[i+1]) for i in edges]
        print("matched", matched, "minimum (mT, mHz)", minimum.x, minimum.fun,
              "roots (mT)", roots, "refinement (mHz)", error)
        assert error < 1e-6 and minimum.success
        assert (not roots and minimum.fun > 0) if matched else len(roots) == 2
