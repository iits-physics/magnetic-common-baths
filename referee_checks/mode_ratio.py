"""Decay-limited spectra of a single spin pair 3 um apart along the magnetization.

The mean FWHM is gamma_11/(2 pi). The ratio 2|Omega_12|/gamma_11
compares the frequency separation with this width. It does not predict
observed peak counts without a model of excitation, broadening and readout.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nv_following"))
import circular_response as cr


def spectrum(branch, bias, order, nphi):
    """Return mean, symmetric and antisymmetric widths, signed splitting and ratio."""
    frequency, m = cr.branch(bias, branch) if branch else (2.87e9, np.array([0., 1.]))
    k = 2 * np.pi * frequency / cr.mx.c
    # The coincident free-space imaginary part is finite (Appendix A).
    # Use the full free-space tensor only at distinct positions.
    local = cr.response_tensor(bias, frequency, 0., order, nphi)
    pair = cr.response_tensor(bias, frequency, 3., order, nphi) + cr.free_green(frequency, 3.)
    scale = 2e3 * cr.mx.HERTZ  # factor of two and Hz to mHz
    mean = scale * (np.vdot(m, local @ m).imag + np.vdot(m, m).real * k**3 / (6*np.pi))
    projected = np.vdot(m, pair @ m)
    cross = scale * projected.imag
    splitting = -scale * projected.real
    return np.array([mean, mean + cross, mean - cross, splitting, abs(splitting) / mean])


def equal_area_peaks(plus, minus, splitting):
    """Count maxima in a hypothetical incoherent sum of equal-area Lorentzians."""
    a, b = plus / 2, minus / 2
    x, y = Polynomial([-splitting / 2, 1]), Polynomial([splitting / 2, 1])
    # The derivative of a/(x^2+a^2) + b/(y^2+b^2) has sign opposite to p.
    p = a*x*(y*y + b*b)**2 + b*y*(x*x + a*a)**2
    roots = p.roots()
    stationary = roots.real[np.abs(roots.imag) < 1e-8]
    return np.count_nonzero(p.deriv()(stationary) > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equal-area-peaks", action="store_true",
                        help="also count peaks assuming equal integrated mode intensities")
    args = parser.parse_args()
    # Regression values in probe order, at 16.5 and 40 mT.
    cases = [
        ("zz", 0, (0.301104, 1.256164)),
        ("NV+", 1, (0.608032, 1.302709)),
        ("NV-", -1, (0.462887, 2.397810)),
    ]
    print("probe bias_mT mean_mHz plus_mHz minus_mHz splitting_mHz ratio"
          + (" equal_area_peaks" if args.equal_area_peaks else ""))
    errors = []
    for label, branch, expected in cases:
        for bias, reference in zip((16.5, 40.), expected):
            coarse = spectrum(branch, bias, 24, 96)
            fine = spectrum(branch, bias, 48, 384)
            errors.append(abs(coarse - fine))
            np.testing.assert_allclose(coarse, fine, atol=1e-6, rtol=0)
            mean, plus, minus, splitting, ratio = fine
            np.testing.assert_allclose(ratio, reference, atol=1e-6, rtol=0)
            np.testing.assert_allclose(mean, (plus + minus) / 2, rtol=1e-14)
            if min(plus, minus) <= 0 or not np.isfinite(fine).all():
                raise ValueError(f"Invalid spectrum for {label} at {bias} mT")
            row = [label, bias, *(f"{value:.9f}" for value in fine)]
            if args.equal_area_peaks:
                row.append(equal_area_peaks(plus, minus, splitting))
            print(*row, flush=True)
    print("Max grid differences (24x96 vs 48x384):",
          f"{np.max(np.array(errors)[:, :4]):.3e} mHz for widths and splitting,",
          f"{np.max(np.array(errors)[:, 4]):.3e} for ratio")


if __name__ == "__main__":
    main()
