"""Render Fig. 5 from the archived sign maps and full-azimuth control scan.

Run from any directory. All input paths are relative to this script. The
default output is figures/Fig5_sign_map.pdf in the manuscript tree, or
Fig5_sign_map.pdf at the root of the unpacked reproduction package.
"""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.name == "validation"
OUTPUT = HERE.parents[1] / "figures" if WORKSPACE else HERE.parent
B_MIN, B_MAX = 16.5, 40.
L_UM = 3.
INK = "#192633"
BLUE, RED, GREEN = "#225886", "#a33f37", "#087660"
POSITIVE, NEGATIVE = "#c6e4f4", "#f9ceb4"


def read_maps():
    """Extract full-cavity maps and the lower NV independent-wall control."""
    maps = {"zz": {}, "minus": {}}
    independent = {}
    with (HERE / "maps.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            probe = row["probe"]
            b = float(row["B_mT"])
            if probe in maps and B_MIN <= b <= B_MAX:
                rho = L_UM * float(row["rho_over_L"])
                maps[probe].setdefault(b, {})[rho] = float(row["full_mHz"])
                if probe == "minus":
                    independent.setdefault(b, {})[rho] = float(row["first_mHz"])
    return maps, independent


def mark(ax, x, y):
    ax.plot(x, y, "o", ms=4.7, mfc="white", mec=INK, mew=1.05, zorder=5)


def zero_contour(rows):
    """Interpolate the unique zero along each row, then interpolate in bias."""
    bias = np.array(sorted(rows))
    rho = np.array(sorted(rows[bias[0]]))
    values = np.array([[rows[b][x] for x in rho] for b in bias])
    if not (np.all(values[:, 0] > 0.) and np.all(values[:, -1] < 0.)):
        raise ValueError("Map does not have the expected limiting signs")
    boundary = []
    for row in values:
        root, = PchipInterpolator(rho, row).roots(extrapolate=False)
        boundary.append(root)
    return PchipInterpolator(bias, boundary)


def sign_panel(ax, rows, cut, limits, ticks, labels, independent=None):
    dense = np.linspace(B_MIN, B_MAX, 600)
    curve = zero_contour(rows)
    zero = curve(dense)
    ax.set(xlim=limits, xticks=ticks, xlabel=r"Separation $\rho$ ($\mu$m)")
    ax.set_facecolor(NEGATIVE)
    ax.fill_betweenx(dense, limits[0], zero, color=POSITIVE, lw=0)
    ax.plot(zero, dense, lw=1.65, color=INK)
    ax.axvline(cut, lw=1.1, color=INK, ls=":")
    if independent is not None:
        ax.plot(zero_contour(independent)(dense), dense, lw=1.75, color=RED, ls="--")
    for b in curve.solve(cut, extrapolate=False):
        mark(ax, cut, b)
    for (x, y), text, color in zip(labels, (r"$C>0$", r"$C<0$"), (BLUE, RED)):
        ax.text(x, y, text, color=color, ha="center", va="center", fontsize=10)


def draw(path):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.labelsize": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    maps, independent = read_maps()
    data = np.genfromtxt(HERE / "figure5_controls.csv", delimiter=",", names=True)
    bias = data["B_mT"]
    fig, axes = plt.subplots(1, 3, figsize=(7.45, 3.58), sharey=True,
                             gridspec_kw={"width_ratios": [1., 1., 1.26]})
    fig.subplots_adjust(left=.085, right=.98, top=.9, bottom=.285, wspace=.16)
    for ax, title in zip(axes, ("(a)  Fixed $zz$, 2.87 GHz", "(b)  Lower NV",
                                r"(c)  Lower NV, $\rho=7.2\,\mu\mathrm{m}$")):
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=7)
        ax.set(ylim=(B_MIN, B_MAX), yticks=[16.5, 20, 25, 30, 35, 40],
               yticklabels=["16.5", "20", "25", "30", "35", "40"])
        ax.tick_params(length=3)
    axes[0].set_ylabel(r"Bias $B$ (mT)")
    sign_panel(axes[0], maps["zz"], 6., (4., 7.2), [4, 5, 6, 7],
               [(4.67, 22.5), (6.54, 31)])
    sign_panel(axes[1], maps["minus"], 7.2, (6.6, 8.55), [6.6, 7.2, 7.8, 8.4],
               [(6.88, 35.5), (7.98, 31)], independent)
    ax = axes[2]
    ax.set(xlim=(-7, 16), xticks=[-5, 0, 5, 10, 15],
           xlabel=r"$C=\delta\gamma_{12}/(2\pi)$ ($\mu$Hz)")
    ax.axvline(0., lw=.9, color="#80858c")
    ax.grid(axis="y", color="#e1e4e7", lw=.6)
    for field, label, color, ls in (
        ("full_mHz", "Full cavity, tracking", BLUE, "-"),
        ("first_mHz", "Independent walls, tracking", RED, "--"),
        ("frozen_mHz", "Full cavity, fixed at 2.408 GHz", GREEN, "-."),
    ):
        ax.plot(1e3 * data[field], bias, color=color, ls=ls, lw=1.75, label=label)
    for b in PchipInterpolator(bias, data["full_mHz"]).roots(extrapolate=False):
        mark(ax, 0., b)
    b_first, = PchipInterpolator(bias, data["first_mHz"]).roots(extrapolate=False)
    ax.plot(0., b_first, "s", ms=4.7, mfc="white", mec=RED, mew=1.05, zorder=5)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, fontsize=8.6, handlelength=2.5, handletextpad=.5,
               columnspacing=1.45, bbox_to_anchor=(.51, .013))
    fig.savefig(path, bbox_inches="tight", pad_inches=.06,
                metadata={"Creator": "Matplotlib", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "Fig5_sign_map.pdf")
    draw(parser.parse_args().output)
