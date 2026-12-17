"""Sensitivity to conductivity, moment polarization and disk profiles.
All rate coefficients are divided by 2 pi. No change to production parameters on disk.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import j1, jv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nv_following"))
import circular_response as cr


def rates(bias, s, conductivity, fixed=False, normal=False, distance=6.):
    frequency = 2.87e9 if fixed or not s else cr.branch(bias, s)[0]
    def walls(q, kz, phi, field, freq):
        # A private solver uses this conductivity in both film and substrate.
        _, permeability, match, _ = cr.local_solver(freq, sigma=conductivity)
        return match(q, kz, permeability(field, phi, "tensor"))

    g = cr.response_tensor(bias, frequency, distance, 24, 96, reflection=walls)
    if normal or not s:
        return 1e3*cr.mx.HERTZ*np.array([2*g[1, 1].imag, -g[1, 1].real])
    return np.array(cr.projected_rates(g, s))


def cross(*args, **kwargs):
    return rates(*args, **kwargs)[0]


def disk_check(bias, s, order, angles):
    # A uniform source disk drives a receiving disk. Project the receiving
    # field onto both 1 and 2*x/R (orthogonal and normalized on a disk).
    frequency = cr.branch(bias, s)[0]
    grid, permeability, match, a = cr.local_solver(frequency)
    q, kz, weights, phi = grid(order, angles)
    upper, lower = match(q, kz, permeability(bias, phi, "tensor"))
    propagation = np.exp(1j*kz)[:, None, None, None]
    upper *= propagation
    lower *= propagation
    k = kz[:, None]
    sn, cs = np.sin(phi), np.cos(phi)

    def source(z):
        return np.stack((1j*s*q[:, None]-z*sn, z*cs), axis=-1)[..., None]

    up = np.linalg.solve(np.eye(2)-lower@upper, lower@(source(-k)+upper@source(k)))
    down = upper@(source(k)+up)
    hy = -k*sn*(up-down)[..., 0, 0] + a*a/k*cs*(up-down)[..., 1, 0]
    hz = q[:, None]*(up+down)[..., 0, 0]
    x = q/2  # radius L/2, center separation L
    uniform = 2*j1(x)/x
    # The odd transform follows by differentiating 2*J1(x)/x.
    odd = (4j*jv(2,x)/x)[:, None]*cs
    base = (weights*uniform/q**2)[:, None]*np.exp(1j*q[:, None]*cs)*(hy-1j*s*hz)

    def coupling(profile):
        g = 1000*cr.mx.HERTZ*np.mean(base*profile, axis=1).sum()/(4*np.pi*cr.mx.GAP**3)
        return np.array([2*g.imag, -g.real])

    return coupling(uniform[:, None]), coupling(odd)


if __name__ == "__main__":
    sigma = cr.mx.CONDUCTIVITY
    for multiple in (1, 2, 3):
        for s in (0, 1, -1):
            # Multiply mHz per pair by 2*N/1000 for the signed differences in Hz.
            lo, hi = [rates(b, s, multiple*sigma, distance=3.) for b in (16.5, 40.)]
            print("3 um: conductivity multiplier, branch, changes [linewidth, frequency] (Hz)",
                  multiple, s, 2*(hi-lo))
    for multiple, branch in [(1, 0), (2, 0), (3, 0), (3, -1)]:
        def value(b):
            return cross(b, branch, multiple*sigma)
        print("6 um: conductivity multiplier, branch, endpoints (mHz), zero (mT)",
              multiple, branch, value(16.5), value(40.), brentq(value, 10., 40.))
    for s in [1, -1]:
        for bias in [16.5, 19.66685746, 40.]:
            print("6 um: branch, field, fixed circular, moving zz, moving circular (mHz)",
                  s, bias, cross(bias, s, sigma, fixed=True),
                  cross(bias, s, sigma, normal=True), cross(bias, s, sigma))
        for bias in [16.5, 40.]:
            coarse = disk_check(bias, s, 24, 96)
            uniform, odd = disk_check(bias, s, 36, 192)
            assert np.max(np.abs(np.array(coarse)-np.array([uniform,odd]))) < 1e-6
            print("3 um: branch, field, uniform and odd [cross, exchange] (Hz), ratios",
                  s, bias, uniform, odd, abs(odd/uniform))
