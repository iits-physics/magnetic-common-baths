"""Plot the cross-decay correction at 7.2 µm from the two archived sweeps.

Run from any directory. The sign map and its intersections with the lower NV
trajectory are interpolated from sweep.csv. The right panel uses extension.csv.
All quantities here use GHz, mT and µHz.
"""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.interpolate import RectBivariateSpline, CubicSpline
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nv_following"))
from circular_response import branch

INK, BLUE, RED, NV = "#193348", "#005a91", "#bb4726", "#753293"
LO, HI = 16.5, 40.


def frequency(bias):
    return branch(bias, -1)[0] / 1e9


def draw():
    s = np.loadtxt(HERE / "sweep.csv", delimiter=",", skiprows=1)
    e = np.loadtxt(HERE / "extension.csv", delimiter=",", skiprows=1)
    f, b = np.unique(s[:, 0]), np.unique(s[:, 1])
    z = s[:, 2].reshape(len(f), len(b))
    np.testing.assert_allclose(s[:, 0], np.repeat(f, len(b)))
    np.testing.assert_allclose(s[:, 1], np.tile(b, len(f)))
    field = RectBivariateSpline(f, b, z)
    ff = np.linspace(f.min(), f.max(), 750)
    bb = np.linspace(LO, HI, 650)
    zz = field(ff, bb).T
    on_path = field.ev(frequency(b), b)
    idx = np.flatnonzero(on_path[:-1] * on_path[1:] < 0)
    roots = np.array([brentq(lambda x: field.ev(frequency(x), x).item(), b[i], b[i+1])
                      for i in idx])
    np.testing.assert_allclose(roots, [23.651989, 34.507096], atol=.001, rtol=0)
    print("Lower NV crossings (mT, GHz)", list(zip(roots.tolist(), frequency(roots).tolist())))

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.right": False,
        "axes.spines.top": False, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
    })
    fig, (a, c) = plt.subplots(1, 2, figsize=(12.6, 5.4))
    fig.subplots_adjust(left=.062, right=.982, bottom=.22, top=.78, wspace=.22)
    fig.suptitle("Cross-decay correction at 7.2 µm separation", x=.062, ha="left",
                 y=.986, fontsize=15, weight="bold")
    for ax, title in [(a, "(a)   Sign map and lower NV trajectory"),
                      (c, "(b)   Fixed-frequency sweeps to 60 mT")]:
        ax.set_title(title, loc="left", pad=10, weight="bold", fontsize=11)
    a.contourf(ff, bb, zz, [-100, 0, 100], colors=["#ffe0cc", "#d7ecf7"])
    a.contour(ff, bb, zz, [0], colors=INK, linewidths=1.7)
    a.set(xlim=(1.65, 2.50), ylim=(LO, HI), ylabel="Bias (mT)",
          xlabel="Probe frequency (GHz)", yticks=[LO, 20, 25, 30, 35, HI],
          xticks=[1.65, 1.775, 1.9, 2.022, 2.15, 2.275, 2.408, 2.5],
          xticklabels=["1.65", "1.775", "1.90", "2.022", "2.15", "2.275", "2.408", "2.50"])
    a.tick_params(axis="x", labelsize=9)
    a.text(1.68, 31, r"$C>0$", color=BLUE, fontsize=12)
    a.text(2.20, 32, r"$C<0$", color=RED, fontsize=12)
    a.plot([1.7750692, 2.02186636], [-.184]*2, transform=a.get_xaxis_transform(),
           color=INK, lw=2.5, clip_on=False)
    a.text(1.898, -.155, "Two crossings at fixed f", transform=a.get_xaxis_transform(),
           ha="center", weight="bold", fontsize=8.7)
    a.xaxis.set_label_coords(.5, -.232)
    a.plot([1.7750692, 2.02186636], [25.22986, 40], "o", color=INK, ms=5, clip_on=False)
    c.axvspan(40, 60, color="#edf0f4")
    c.axhline(0, lw=.9, color=INK)
    c.axvline(40, ls=":", color=INK)
    c.text(50, 13.5, "Extended sweep", ha="center", color="#576577")
    c.set(xlim=(LO, 60), ylim=(-5, 16), xticks=[LO, 25, 30, 35, 40, 45, 50, 55, 60],
          xlabel="Bias (mT)", ylabel=r"$C=\delta\gamma_{12}/(2\pi)$ (µHz)")
    c.xaxis.set_label_coords(.5, -.232)
    fixed = []
    for x, color, label in [(1.9, BLUE, "1.900 GHz"),
                            (frequency(LO), RED, r"$f_-(16.5\,\mathrm{mT})\approx2.408$ GHz")]:
        a.axvline(x, color=color, ls="--", lw=1.35)
        t = e[np.isclose(e[:, 0], x, rtol=0, atol=1e-7)]
        curve = CubicSpline(t[:, 1], t[:, 2])
        c.plot(t[:, 1], t[:, 2], color=color, lw=2.1)
        fixed.append(Line2D([], [], color=color, ls="--", lw=1.6, label=label))
        for y in curve.roots(extrapolate=False):
            c.plot(y, 0, "o", mec=color, mfc="white", mew=1.5, ms=5)
            c.annotate(f"{y:.2f}", (y, 0), xytext=(0, 10 if color == BLUE or y > 40 else -28),
                       textcoords="offset points", ha="center", color=color, weight="bold", fontsize=9)
    a.plot(frequency(bb), bb, color=NV, lw=2.1)
    a.plot(frequency(roots), roots, "D", mec="white", mfc=NV, ms=7, mew=1.1)
    for y, target in zip(roots, [(2.065, 20.25), (1.99, 36)]):
        a.annotate(f"{y:.2f} mT", (frequency(y), y), xytext=target,
                   ha="left", va="center", color=NV, weight="bold", fontsize=9,
                   arrowprops=dict(arrowstyle="-", color=NV, shrinkB=5, lw=1))
    a.legend(handles=[Line2D([], [], color=INK, lw=1.6, label=r"$C=0$"),
                      Line2D([], [], color=NV, marker="D", ms=5, label=r"Lower NV $f_-(B)$"),
                      *fixed], ncol=4, loc="lower left", bbox_to_anchor=(0, 1.117),
             columnspacing=1.25, handlelength=1.9, handletextpad=.5,
             frameon=False, fontsize=9, borderaxespad=0)
    c.legend(handles=[Line2D([], [], color=k.get_color(), lw=2.1, label=k.get_label())
                      for k in fixed], ncol=2, loc="lower left", bbox_to_anchor=(0, 1.117),
             frameon=False, fontsize=9, borderaxespad=0)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / ("frequency_window." + ext), dpi=160, bbox_inches="tight",
                    metadata={"Creator": "Matplotlib", "CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    draw()
