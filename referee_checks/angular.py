"""Decompose the fixed zz cavity response into the angular mean and the remainder.
The mean is taken after summing all round trips. Units are mHz per pair.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.special import j0

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nv_following"))
from circular_response import mx


def decompose(bias, distance_um, order, angles, model="tensor", low_q=False):
    q, kz, weight, phi = mx.grid(order, angles)
    if low_q:
        # Keep the propagating panel and truncate the evanescent integral at q=0.5.
        y, w = mx.nodes(order, 0., np.sqrt(.5**2-mx.A**2))
        ev = np.hypot(mx.A, y)
        q, kz, weight = (np.r_[q[:order], ev], np.r_[kz[:order], 1j*y],
                         np.r_[weight[:order], w*ev**2])
    upper, lower = mx.film_reflections(q, kz, mx.permeability(bias, phi, model))
    propagation = np.exp(1j*kz)[:, None, None, None]
    upper *= propagation
    lower *= propagation
    seed = np.array([[1.], [0.]])
    up = np.linalg.solve(np.eye(2)-lower@upper, lower@(seed+upper@seed))
    down = upper@(seed+up)
    amplitude = (up+down)[..., 0, 0]
    x = q*distance_um*1e-6/mx.GAP
    mean = amplitude.mean(axis=1)*j0(x)
    total = (amplitude*np.cos(x[:, None]*np.cos(phi))).mean(axis=1)
    return 2e3*mx.HERTZ*np.imag(np.array([mean,total-mean,total])@weight)/(4*np.pi*mx.GAP**3)


if __name__ == "__main__":
    for b, rho in [(8.,3.), (16.5,6.), (19.66685746,6.), (40.,6.)]:
        result = decompose(b, rho, 36, 192)
        assert max(abs(result-decompose(b,rho,26,144))) < 1e-6
        print("bias, separation, [mean, remainder, total]", b, rho, result)
    print('scalar',decompose(8.,3.,36,192,'scalar'))
    print('tensor at 8 mT, 3 um for q < 0.5', decompose(8., 3., 36, 192, low_q=True))
