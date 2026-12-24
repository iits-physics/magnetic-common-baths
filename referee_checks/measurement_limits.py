"""Measurement benchmarks for one aligned pair at 3 um in the reference films.

Use lifetime-limited spectra, separately prepared modes and equal independent
frequency errors. The equal-width criterion is not a criterion for two maxima.
Ramsey estimates neglect dead time and assume tracked common frequency shifts.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from mode_ratio import cr, spectrum


def checked_spectrum(branch, bias):
    coarse = spectrum(branch, bias, 24, 96)
    fine = spectrum(branch, bias, 48, 384)
    np.testing.assert_allclose(coarse, fine, rtol=0, atol=1e-6)
    return fine


def survival_peak(widths_mHz):
    """Maximise |P+ - P-| for unit initial single-excitation population."""
    rates = 2 * np.pi * 1e-3 * np.asarray(widths_mHz)
    if min(rates) <= 0 or rates[0] == rates[1]:
        raise ValueError("Expected distinct positive rates")
    time = np.log(rates[0] / rates[1]) / (rates[0] - rates[1])

    def contrast(t):
        plus, minus = np.exp(-rates * t)
        return abs(plus - minus)

    result = minimize_scalar(lambda t: -contrast(t), bounds=(0, 10 / min(rates)),
                             method="bounded")
    if not result.success:
        raise RuntimeError(result.message)
    np.testing.assert_allclose([result.x, -result.fun], [time, contrast(time)], rtol=1e-6)
    return time, contrast(time)


def main():
    # A frequency-to-field conversion, not a detuning tolerance.
    field_fT = 1e15 * 1e-3 / cr.GYROMAGNETIC_HZ_T
    print(f"Axial NV field difference for 1 mHz: {field_fT:.6f} fT")
    np.testing.assert_allclose(field_fT, 36, atol=.5, rtol=0)

    tau = 86400. / 4  # seconds per frequency in one day, two modes at each bias
    print("At 40 mT: extra FWHM for mean width = separation, survival peak time and contrast")
    print("Across 16.5 to 40 mT: per-frequency Ramsey uncertainty and C^2 V^2 T_R at SNR 1")
    print("probe extra_mHz time_s contrast sigma_f_mHz C2V2TR_s")
    results = []
    for label, branch in [("zz", 0), ("NV+", 1), ("NV-", -1)]:
        low = checked_spectrum(branch, 16.5)
        mean, plus, minus, splitting, _ = checked_spectrum(branch, 40.)
        extra = abs(splitting) - mean
        time, contrast = survival_peak([plus, minus])
        # The change of the signed splitting has standard error 2 sigma_f.
        sigma = abs(splitting - low[3]) / 2
        requirement = 1 / (tau * (2 * np.pi * sigma * 1e-3)**2)
        row = (extra, time, contrast, sigma, requirement)
        print(label, *(f"{v:.8f}" for v in row), flush=True)
        results.append(row)

    extra, time, contrast, sigma, requirement = np.array(results).T
    np.testing.assert_allclose(extra, [.33, .71, 1.66], atol=.005, rtol=0)
    np.testing.assert_allclose(sigma, [.270, .357, .556], atol=.0005, rtol=0)
    np.testing.assert_allclose(requirement[1:], [9.2, 3.8], atol=.05, rtol=0)
    np.testing.assert_allclose(time[1:], [69, 139], atol=.5, rtol=0)
    np.testing.assert_allclose(contrast[1:], [.151, .245], atol=.0005, rtol=0)


if __name__ == "__main__":
    main()
