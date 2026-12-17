"""Recompute tabulated Maxwell results and render manuscript Figs. 1–4.

Run from any directory. Use --from-data to redraw the figures from the archived
tables. The bias plots use the same spin number for both ensembles (N = 1000).
"""
import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.optimize import brentq

import compare_maxwell as mx

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
COLORS = ["#225886", "#a33f37", "#087660"]
MUTED = "#505660"
LINES = ["-", "--", "-."]
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.labelsize": 10,
                     "pdf.fonttype": 42, "savefig.dpi": 180})


def write_table(name, columns):
    np.savetxt(HERE / (name + ".csv"), np.column_stack(list(columns.values())),
               header=",".join(columns), delimiter=",", comments="", fmt="%.12g")


def reflection_table():
    q = np.geomspace(0.02, 30, 800)
    kz = 1j * np.sqrt(q*q - mx.A**2)
    angles = np.array([0., np.pi/2])
    top, bottom = mx.film_reflections(q, kz, mx.permeability(8., angles, "tensor"))
    scalar, _ = mx.film_reflections(q, kz, mx.permeability(8., angles[:1], "scalar"))
    write_table("fig2_wall_reflection", {"q": q, "parallel": abs(top[:,0,0,0]),
                "perp_top": abs(top[:,1,0,0]), "perp_bottom": abs(bottom[:,1,0,0]),
                "scalar": abs(scalar[:,0,0,0])})


def tensor_grid():
    q, kz, weights, _ = mx.grid(26, 1)
    # Parallel uniform magnetizations and identical walls make the midplane zz
    # round-trip amplitude even in each in-plane wave-vector component.
    phi = (np.arange(48) + .5) * np.pi / 96
    return q, kz, weights, phi


def response_parallel(bias, grid, distances_um):
    q, kz, weights, phi = grid
    tensor = mx.permeability(bias, phi, "tensor")
    top, bottom = mx.film_reflections(q, kz, tensor)
    phase = np.exp(1j*kz)[:,None,None,None]
    upper, lower = phase*top, phase*bottom
    seed = np.array([[1.], [0.]])
    upward = np.linalg.solve(np.eye(2)-lower@upper, lower@(seed+upper@seed))
    downward = upper@(seed+upward)
    spectral = weights[:,None]*(upward+downward)[...,0,0]
    kx = (q[:,None]*np.cos(phi)).ravel()
    phases = np.cos(np.outer(np.asarray(distances_um)*1e-6/mx.GAP, kx))
    g = (phases@spectral.ravel())/(len(phi)*4*np.pi*mx.GAP**3)
    return 2e3*mx.HERTZ*g.imag, -1e3*mx.HERTZ*g.real


def free_exchange(distances_um):
    rho = distances_um*1e-6
    kr = rho*mx.OMEGA/mx.c
    free_zz = np.exp(1j*kr)*(kr**2+1j*kr-1)/(4*np.pi*rho**3)
    return -1e3*mx.HERTZ*free_zz.real


def spin_pair_table(grid):
    rho = np.unique(np.r_[np.linspace(1.2, 8, 341), 3., 6.])
    free = free_exchange(rho)
    columns = {"rho_um": rho, "free_exchange_mHz": free}
    for b, key in ((8., "8"), (16.5, "16p5"), (40., "40")):
        cross, exchange = response_parallel(b, grid, rho)
        columns["cross_" + key + "_mHz"] = cross
        columns["exchange_" + key + "_mHz"] = exchange
        columns["total_" + key + "_mHz"] = exchange + free
    write_table("fig3_spin_pair", columns)


def ensemble_table(grid):
    benchmark = np.genfromtxt(HERE / "bias_scan.csv", names=True, delimiter=",")
    root = brentq(lambda b: response_parallel(b, grid, [6.])[0][0], 19., 21.)
    selected = np.unique(np.r_[benchmark["B_mT"][::5], root])
    # Convert mHz to Hz after weighting a pair coupling by N=1000.
    columns = {"B_mT": selected}
    for name, factor in (("scalar_cross_mHz", 2), ("parallel_cross_mHz", 2),
                         ("scalar_exchange_mHz", 1), ("parallel_exchange_mHz", 1)):
        columns[name.replace("_mHz", "_3um_Hz")] = factor*np.interp(
            selected, benchmark["B_mT"], benchmark[name])
    columns["parallel_cross_6um_Hz"] = np.array([
        2*response_parallel(b, grid, [6.])[0][0] for b in selected])
    write_table("fig4_ensemble", columns)


def panel(ax, letter, title):
    ax.set_title(f"({letter})  {title}", loc="left", fontsize=10, fontweight="semibold")
    ax.tick_params(direction="out", length=3)
    ax.grid(axis="y", alpha=.15, linewidth=.6)


def save(fig, name):
    fig.savefig(PAPER/name, bbox_inches="tight", pad_inches=.07,
                metadata={"Creator":"Matplotlib", "CreationDate":None})
    plt.close(fig)


def schematic():
    fig, (geo, flow) = plt.subplots(1,2,figsize=(7.0,3.05),
                                    gridspec_kw={"width_ratios":[1.2,1]})
    for ax in (geo, flow):
        ax.set(xlim=(0,1), ylim=(0,1)); ax.axis("off")
    geo.set_title("(a)  Cavity geometry", loc="left", fontweight="semibold", fontsize=10)
    flow.set_title("(b)  From film response to spin spectra", loc="left", fontweight="semibold", fontsize=10)
    for y, h, color in [(0.02,.12,"#dce2e6"),(.14,.1,"#e4aa83"),(.73,.1,"#e4aa83"),(.83,.12,"#dce2e6")]:
        geo.add_patch(Rectangle((.06,y),.84,h,color=color,lw=0))
    for y in [.080,.891]:
        geo.text(.49,y,"Conducting substrate",ha="center",va="center",fontsize=8)
    for y in [.19,.78]:
        geo.text(.10,y,"Ferromagnetic film",va="center",fontsize=8)
        geo.annotate("",(.83,y),(.65,y),arrowprops=dict(arrowstyle="-|>",lw=1.25,color="#703518"))
        geo.text(.64,y,r"$\mathbf{B},\mathbf{M}$",ha="right",va="center",fontsize=8)
    geo.text(.49,.66,"Vacuum gap",ha="center",fontsize=8,color=MUTED)
    for x,s in [(.32,"A"),(.66,"B")]:
        geo.plot(x,.445,"o",color=COLORS[0],ms=4)
        geo.annotate("",(x,.61),(x,.445),arrowprops=dict(arrowstyle="-|>",lw=1.4,color=COLORS[0]))
        geo.text(x-.04,.49,s,ha="right",va="center",fontweight="semibold",color=COLORS[0])
    geo.annotate("",(.66,.38),(.32,.38),arrowprops=dict(arrowstyle="<->",lw=.85))
    geo.text(.49,.325,r"$\rho\parallel\mathbf{M}$",ha="center")
    geo.annotate("",(.94,.73),(.94,.24),arrowprops=dict(arrowstyle="<->",lw=.9))
    geo.text(.97,.48,r"$L$",va="center")
    geo.annotate("",(.12,.415),(.12,.285),arrowprops=dict(arrowstyle="->",lw=.9))
    geo.annotate("",(.23,.285),(.12,.285),arrowprops=dict(arrowstyle="->",lw=.9))
    geo.text(.112,.43,r"$z$",ha="center",fontsize=8); geo.text(.25,.28,r"$x$",va="center",fontsize=8)
    boxes=[(".82",r"Gyrotropic film: $\mathbf{\mu}(\omega,B)$"),
           (".60",r"Two wall reflection matrices"),
           (".38",r"Midplane response $\mathcal{G}^{\rm sc}_{BB,zz}$")]
    for y, label in boxes:
        y=float(y)
        flow.add_patch(FancyBboxPatch((.10,y-.058),.84,.116,boxstyle="round,pad=0.012",
                       facecolor="#f1f5f7",edgecolor="#98acb7",lw=.75))
        flow.text(.52,y,label,ha="center",va="center",fontsize=8.6)
    for y in (.82,.60):
        flow.annotate("",(.52,y-.145),(.52,y-.072),arrowprops=dict(arrowstyle="->",lw=1))
    for x,s,c in [(.27,r"$\mathrm{Im}\,\mathcal{G}^{\rm sc}$",COLORS[0]),
                  (.77,r"$\mathrm{Re}\,\mathcal{G}^{\rm sc}$",COLORS[1])]:
        flow.annotate("",(x,.197),(.52,.305),arrowprops=dict(arrowstyle="->",lw=1,color=c))
        flow.text(x,.151,s,ha="center",color=c)
    flow.text(.27,.045,"Cross decay",ha="center",fontsize=9)
    flow.text(.77,.045,"Exchange",ha="center",fontsize=9)
    fig.subplots_adjust(wspace=.16)
    save(fig,"Fig1_schematic.pdf")


def figure2():
    d = np.genfromtxt(HERE/"fig2_wall_reflection.csv",names=True,delimiter=",")
    fig,ax=plt.subplots(figsize=(6.2,3.25))
    for key,label,color,ls in [
        ("parallel",r"Tensor, $\mathbf{k}_\parallel\parallel\mathbf{M}$ (both walls)",COLORS[0],"-"),
        ("perp_top",r"Tensor, $\mathbf{k}_\parallel\perp\mathbf{M}$ (top)",COLORS[1],"--"),
        ("perp_bottom",r"Tensor, $\mathbf{k}_\parallel\perp\mathbf{M}$ (bottom)",COLORS[2],"-."),
        ("scalar","Scalar benchmark",MUTED,":")]:
        ax.plot(d["q"],d[key],ls,color=color,lw=1.9,label=label)
    ax.set(xscale="log",xlim=(.02,30),ylim=(0,3.4),xlabel=r"In-plane wave number $q=k_\perp L$",
           ylabel=r"TE reflection magnitude $|r_{ss}|$")
    ax.grid(axis="y",alpha=.15);ax.legend(loc="upper left",fontsize=8.1)
    save(fig,"Fig2_reflection_map.pdf")


def figure3():
    d=np.genfromtxt(HERE/"fig3_spin_pair.csv",names=True,delimiter=",")
    fig,axes=plt.subplots(1,2,figsize=(6.7,3.05),layout="constrained")
    for i,(ax,col,title) in enumerate(zip(axes,["cross","exchange"],
                                          ["Cross decay","Exchange correction"])):
        for k,txt,color,ls in zip(["8","16p5","40"],["8","16.5","40"],COLORS,LINES):
            ax.plot(d["rho_um"],d[col+"_"+k+"_mHz"],ls,color=color,lw=1.5,label=txt+" mT")
        ax.axvline(6,color=".53",ls=":",lw=1)
        ax.axhline(0,color=".62",lw=.65)
        ax.set(xlim=(1.2,8),xticks=[2,4,6,8],xlabel=r"Separation $\rho$ ($\mu$m)")
        panel(ax,"ab"[i],title)
    axes[0].set_ylabel(r"$\delta\gamma_{12}/(2\pi)$ (mHz)")
    axes[1].set_ylabel(r"$\Omega_{12}^{\rm sc}/(2\pi)$ (mHz)")
    axes[0].set_yscale("symlog",linthresh=.025)
    axes[0].set_yticks([-.05,0,.05,.2,1,4],labels=["−0.05","0","0.05","0.2","1","4"])
    axes[0].legend(fontsize=7.7,loc="upper right")
    save(fig,"Fig3_single_spin_kernels.pdf")


def figure4():
    d=np.genfromtxt(HERE/"fig4_ensemble.csv",names=True,delimiter=",")
    fig,axes=plt.subplots(1,3,figsize=(7.2,3.25),layout="constrained")
    for i,(ax,key,title) in enumerate(zip(axes,["cross","exchange","cross"],
                       ["Linewidth difference"+ "\n" +r"$\rho=3\,\mu$m", "Frequency difference" + "\n" + r"$\rho=3\,\mu$m", "Linewidth difference" + "\n" + r"$\rho=6\,\mu$m"])):
        rng="6um" if i==2 else "3um"
        ax.axhline(0,color=".55",lw=.7);ax.axvline(16.5,ls=":",lw=1,color=".4")
        scale = 2 if key == "exchange" else 1
        ax.plot(d["B_mT"],scale*d["parallel_"+key+"_"+rng+"_Hz"],color=COLORS[0],lw=1.65,label="Tensor")
        if i<2:
            ax.plot(d["B_mT"],scale*d["scalar_"+key+"_3um_Hz"],"--",color=COLORS[1],lw=1.45,label="Scalar")
        ax.set(xlim=(3,70),xticks=[10,30,50,70],xlabel=r"Bias $B$ (mT)")
        panel(ax,"abc"[i],title)
    root=d["B_mT"][np.argmin(np.abs(d["parallel_cross_6um_Hz"]))]
    axes[2].plot(root,0,"o",mfc="white",mec=COLORS[0],ms=4,zorder=4)
    axes[2].annotate(f"{root:.2f} mT",(root,0),xytext=(5,17),textcoords="offset points",
                     fontsize=7.4,arrowprops=dict(arrowstyle="-",lw=.6))
    for ax,label in zip(axes,[r"$2\delta\gamma_{AB}^{\rm br}/(2\pi)$ (Hz)",
                              r"$2\Omega_{AB}^{\rm br,sc}/(2\pi)$ (Hz)",
                              r"$2\delta\gamma_{AB}^{\rm br}/(2\pi)$ (Hz)"]):
        ax.set_ylabel(label)
    axes[0].legend(fontsize=7.8)
    save(fig,"Fig4_bright_observables.pdf")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-data",action="store_true")
    args=parser.parse_args()
    if not args.from_data:
        reflection_table()
        grid=tensor_grid()
        spin_pair_table(grid)
        ensemble_table(grid)
    schematic()
    figure2()
    figure3()
    figure4()
