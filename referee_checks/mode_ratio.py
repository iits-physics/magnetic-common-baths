"""Decay-limited spectra of a single spin pair 3 um apart along the magnetization.

The mean FWHM is gamma_11/(2 pi). The ratio 2|Omega_12|/gamma_11
compares the frequency separation with this width. It does not predict
observed peak counts without a model of excitation, broadening and readout.
"""
import argparse
import sys
from functools import partial
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nv_following"))
import circular_response as cr
from exchange_walls import film_walls


def spectrum(branch, bias, order, nphi, reflection=None):
    """Return mean, symmetric and antisymmetric widths, signed splitting and ratio."""
    frequency, m = cr.branch(bias, branch) if branch else (2.87e9, np.array([0., 1.]))
    k = 2 * np.pi * frequency / cr.mx.c
    # The coincident free-space imaginary part is finite (Appendix A).
    # Use the full free-space tensor only at distinct positions.
    local = cr.response_tensor(bias, frequency, 0., order, nphi, reflection=reflection)
    pair = cr.response_tensor(bias, frequency, 3., order, nphi, reflection=reflection)
    pair += cr.free_green(frequency, 3.)
    scale = 2e3 * cr.mx.HERTZ  # factor of two and Hz to mHz
    mean = scale * (np.vdot(m, local @ m).imag + np.vdot(m, m).real * k**3 / (6*np.pi))
    projected = np.vdot(m, pair @ m)
    cross = scale * projected.imag
    splitting = -scale * projected.real
    return np.array([mean, mean + cross, mean - cross, splitting, abs(splitting) / mean])


def peak_count(plus, minus, splitting, area_ratio=1.):
    """Count maxima of an incoherent Lorentzian sum for integrated areas A+/A-."""
    a, b = plus / 2, minus / 2
    x, y = Polynomial([-splitting / 2, 1]), Polynomial([splitting / 2, 1])
    # The derivative of r*a/(x^2+a^2) + b/(y^2+b^2) has sign opposite to p.
    p = area_ratio*a*x*(y*y + b*b)**2 + b*y*(x*x + a*a)**2
    roots = p.roots()
    stationary = roots.real[np.abs(roots.imag) < 1e-8]
    return np.count_nonzero(p.deriv()(stationary) > 0)


def conductivity_walls(q, kz, phi, bias, frequency, factor):
    """Change the conductivity of both the film and its substrate."""
    _, permeability, match, _ = cr.local_solver(frequency, sigma=factor*cr.mx.CONDUCTIVITY)
    return match(q, kz, permeability(bias, phi, "tensor"))


def check_films(cases):
    print("model probe ratio_16.5mT ratio_40mT")
    models = {
        "exchange_free": partial(film_walls, boundary="free"),
        "exchange_pinned": partial(film_walls, boundary="pinned"),
        "local_sigma_x2": partial(conductivity_walls, factor=2),
        "local_sigma_x3": partial(conductivity_walls, factor=3),
    }
    for model, reflection in models.items():
        for label, branch, _ in cases:
            low, high = [spectrum(branch, b, 24, 96, reflection)[-1] for b in (16.5, 40.)]
            print(model, label, f"{low:.9f}", f"{high:.9f}", flush=True)
            if not 0 < low < high or not np.isfinite(high):
                raise ValueError(f"Unexpected linewidth ratios for {model} {label}")
            # Refine the two examples reported in the sensitivity discussion.
            if model == "exchange_pinned" and branch == 1:
                fine = spectrum(branch, 16.5, 36, 192, reflection)[-1]
                np.testing.assert_allclose([low, fine], 1.004960, atol=1e-6, rtol=0)
            if model == "local_sigma_x3" and branch == 0:
                fine = spectrum(branch, 40., 36, 192, reflection)[-1]
                np.testing.assert_allclose([high, fine], 0.883435, atol=1e-6, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equal-area-peaks", action="store_true",
                        help="also count peaks assuming equal integrated mode intensities")
    parser.add_argument("--sensitivity", action="store_true",
                        help="check relative mode weights at 40 mT and film-model dependence")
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
    readout = []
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
                row.append(peak_count(plus, minus, splitting))
            if args.sensitivity and bias == 40.:
                peaks = [peak_count(plus, minus, splitting, r) for r in (1., .25)]
                np.testing.assert_array_equal(peaks, [2, 2 if branch == -1 else 1])
                readout.append((label, *peaks))
            print(*row, flush=True)
    print("Max grid differences (24x96 vs 48x384):",
          f"{np.max(np.array(errors)[:, :4]):.3e} mHz for widths and splitting,",
          f"{np.max(np.array(errors)[:, 4]):.3e} for ratio")
    if args.sensitivity:
        print("reference_40mT peaks_A+/A-=1 peaks_A+/A-=1/4")
        for row in readout:
            print(*row)
        check_films(cases)


if __name__ == "__main__":
    main()
