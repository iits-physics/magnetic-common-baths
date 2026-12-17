"""Two uniform, coplanar disks, centers 3 um apart along x, 1000 NVs each.
Run with python3 disk_average.py > disk_average.csv. Cavity contributions in Hz.
"""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.special import j1

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nv_following"))
from circular_response import branch, local_solver, mx

DIAMETERS = np.array([0., .25, .5, 1., 1.5, 2., 2.5, 3.])


def rates(bias, s, order, nphi):
    frequency, _ = branch(bias, s)
    grid, permeability, match, a = local_solver(frequency)
    q, kz, weight, phi = grid(order, nphi)
    top, bottom = match(q, kz, permeability(bias, phi, "tensor"))
    phase = np.exp(1j*kz)[:, None, None, None]
    top, bottom = phase*top, phase*bottom
    k, radius = kz[:, None], q[:, None]
    sn, cs = np.sin(phi), np.cos(phi)

    def launch(z):
        return np.stack((1j*s*radius-z*sn, z*cs), axis=-1)[..., None]

    up = np.linalg.solve(np.eye(2)-bottom@top, bottom@(launch(-k)+top@launch(k)))
    down = top@(launch(k)+up)
    ey, ez = (up-down)[..., 0, 0], (up-down)[..., 1, 0]
    hy = -k*sn*ey + a*a/k*cs*ez
    hz = radius*(up+down)[..., 0, 0]
    center_phase = np.exp(1j*radius*cs*3e-6/mx.GAP)
    radial = weight/q**2 * np.mean(center_phase*(hy-1j*s*hz), axis=1)
    x = DIAMETERS[:, None]*.5e-6*q/mx.GAP
    disk = np.divide(2*j1(x), x, out=np.ones_like(x), where=x!=0)
    kernel = (disk**2 @ radial)/(4*np.pi*mx.GAP**3)
    # 2N bright-mode differences and Hz conversion (mx.HERTZ uses Hz).
    return 2000*mx.HERTZ*np.stack((2*kernel.imag, -kernel.real), axis=-1)


def changes(order, nphi):
    return np.column_stack([rates(40., s, order, nphi)-rates(16.5, s, order, nphi)
                            for s in (1, -1)])


if __name__ == "__main__":
    result = changes(48, 288)
    error = np.max(abs(result-changes(36, 192)))
    print(f"Maximum refinement difference: {error:.3g} Hz", file=sys.stderr)
    reference = Path(__file__).resolve().parents[1]/"nv_following"/"tensor_endpoints.csv"
    with reference.open() as f:
        points = list(csv.DictReader(f))
    expected = []
    for s in (1, -1):
        pair = sorted((r for r in points if int(r["ms"]) == s), key=lambda r:float(r["bias_mT"]))
        expected.extend(2*(float(pair[1][key])-float(pair[0][key]))
                        for key in ("cross_sc_mHz", "exchange_sc_mHz"))
    print(f"Point-limit difference: {np.max(abs(result[0]-expected)):.3g} Hz", file=sys.stderr)
    assert error < 1e-6 and np.max(abs(result[0]-expected)) < 1e-6
    writer = csv.writer(sys.stdout)
    writer.writerow(["diameter_um", "upper_linewidth_Hz", "upper_frequency_Hz",
                     "lower_linewidth_Hz", "lower_frequency_Hz"])
    writer.writerows(np.column_stack((DIAMETERS, result)))
