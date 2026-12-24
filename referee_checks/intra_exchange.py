"""Quasistatic intra-ensemble exchange for aligned NV centers.

For a uniform excitation u_i = 1/sqrt(N), (J u)_i is the row sum of J
divided by sqrt(N). The uniform excitation is an eigenvector of J exactly
when the sums are equal. Their median absolute deviation (MAD) measures
typical variation only. It gives neither a linewidth nor a mode splitting.

The points are independent, with no minimum spacing. Rare close pairs
can dominate the RMS variation, so we report unscaled MADs in Hz.
"""
import numpy as np
from scipy.constants import h, mu_0, physical_constants
from scipy.spatial.distance import pdist, squareform


GE = 2.00231930436256
MU_B = physical_constants["Bohr magneton"][0]
# For either circular moment (g_e mu_B / sqrt(2)) (y +/- i z), the
# contraction with I - 3 rhat rhat gives the angular factor below.
J_PARALLEL_HZ = mu_0 * (GE * MU_B)**2 / (4 * np.pi * h * (3e-6)**3)


def uniform_points(rng, count, dimension, diameter_um):
    """Uniform in disk area (xy) or sphere volume (xyz), in micrometres."""
    directions = rng.normal(size=(count, dimension))
    radii = 0.5 * diameter_um * rng.random((count, 1))**(1 / dimension)
    return directions * (radii / np.linalg.norm(directions, axis=1)[:, None])


def exchange_sums_hz(points_um):
    """Sum Omega_ij^(0)/(2 pi) over j != i, with the NV axis along x."""
    r = pdist(points_um)
    cos_squared = (pdist(points_um[:, :1]) / r)**2
    j = J_PARALLEL_HZ * (3 / r)**3 * (3 * cos_squared - 1) / 2
    return squareform(j).sum(axis=1)


def main():
    # Check the sign, angular dependence and inverse cube at known distances.
    for end, factor in [([3, 0], 1), ([0, 3], -0.5), ([6, 0], 0.125)]:
        np.testing.assert_allclose(exchange_sums_hz(np.array([[0, 0], end])),
                                   np.full(2, factor * J_PARALLEL_HZ))
    np.testing.assert_allclose(J_PARALLEL_HZ, 1.927445e-3, rtol=1e-6)
    rng = np.random.default_rng(12345)
    print("N=1000, 40 realizations per geometry, seed=12345")
    print("geometry diameter_um median_MAD_Hz Q1_MAD_Hz Q3_MAD_Hz")
    for dimension, diameter in [(2, 1), (2, 3), (3, 3)]:
        mads = []
        for _ in range(40):
            points = uniform_points(rng, 1000, dimension, diameter)
            sums = exchange_sums_hz(points)
            mads.append(np.median(np.abs(sums - np.median(sums))))
        q1, median, q3 = np.percentile(mads, [25, 50, 75])
        geometry = "disk" if dimension == 2 else "sphere"
        print(geometry, diameter, f"{median:.4f} {q1:.4f} {q3:.4f}")


if __name__ == "__main__":
    main()
