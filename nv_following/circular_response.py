"""Uncompensated on-axis NV transitions between two uniformly magnetized films.

The columns and rows of response_tensor are laboratory y,z. Its units are m^-3.
Each frequency gets its own vacuum light line, conducting permittivity, film
susceptibility, substrate modes and quadrature. No solver globals are mutated.
"""
import argparse
import importlib.util
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.constants import epsilon_0, h, physical_constants

HERE = Path(__file__).resolve().parent
COMPARISON = HERE.parent / "tensor"  # Reproduction archive.
if not COMPARISON.is_dir():
    COMPARISON = HERE.parents[1] / "tensor_comparison"  # Manuscript workspace.
sys.path.insert(0, str(COMPARISON))
import compare_maxwell as mx

GE = 2.00231930436256
GYROMAGNETIC_HZ_T = GE*physical_constants["Bohr magneton"][0]/h
ZERO_FIELD_HZ = 2.87e9


def branch(bias_mT, s):
    """s=+1 or -1 labels |ms=s>; moment is <0|m|s> up to one common phase."""
    if s not in (-1,1):
        raise ValueError("s must be +1 or -1")
    return ZERO_FIELD_HZ+s*GYROMAGNETIC_HZ_T*bias_mT/1000, np.array([1.,1j*s])


def local_solver(frequency_hz, sigma=None):
    # The submitted fixed-frequency solver stores its parameters at module scope.
    # Load a private instance so two frequencies/callers cannot affect each other.
    spec = importlib.util.spec_from_file_location("nv_wall_solver", mx.__file__)
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)
    solver.FREQUENCY = frequency_hz
    solver.OMEGA = 2*np.pi*frequency_hz
    solver.A = solver.OMEGA*mx.GAP/mx.c
    conductivity = mx.CONDUCTIVITY if sigma is None else sigma
    solver.EPS = 1+1j*conductivity/(epsilon_0*solver.OMEGA)
    return solver.grid, solver.permeability, solver.film_reflections, solver.A


def response_tensor(bias_mT,frequency_hz,distance_um=3.,order=32,nphi=192,
                    reflection=None,model="tensor"):
    """Full scattering kernel for source and receiver at the midplane, separation along x.
    
    reflection(q,kz,phi,bias_mT,frequency_hz) returns (top,bottom); each has
    shape (nq,nphi,2,2) in the TE electric E_v/a, TM electric E_u/a basis.
    """
    grid,permeability,match,a=local_solver(frequency_hz)
    q,kz,w,phi=grid(order,nphi)
    if reflection is None:
        top,bottom=match(q,kz,permeability(bias_mT,phi,model))
    else:
        top,bottom=reflection(q,kz,phi,bias_mT,frequency_hz)
    z=kz[:,None]
    radial=q[:,None]
    sine=np.sin(phi)
    cosine=np.cos(phi)
    # Magnetic source dipoles m_y,m_z launch E proportional to -k cross m.
    # Sources in the columns, TE/TM waves in the rows.
    def source(k):
        out=np.zeros((len(q),len(phi),2,2),complex)
        out[...,0,0]=-k*sine
        out[...,0,1]=radial
        out[...,1,0]=k*cosine
        return out
    # H_y = H_u sin(phi)+H_v cos(phi); H_z=q E_v/a.
    def magnetic_receiver(k):
        out=np.zeros((len(q),len(phi),2,2),complex)
        out[...,0,0]=-k*sine
        out[...,0,1]=a*a/k*cosine
        out[...,1,0]=radial
        return out
    roundtrip=np.exp(1j*kz)[:,None,None,None]
    rt=roundtrip*top
    rb=roundtrip*bottom
    source_up, source_down=source(z),source(-z)
    up=np.linalg.solve(np.eye(2)-rb@rt,rb@(source_down+rt@source_up))
    down=rt@(source_up+up)
    green=magnetic_receiver(z)@up+magnetic_receiver(-z)@down
    lateral_phase=np.exp(1j*radial*cosine*distance_um*1e-6/mx.GAP)
    weights=w/q**2  # original zz quadrature already incorporated both z projections
    return np.einsum("q,qp,qpij->ij",weights,lateral_phase,green)/(len(phi)*4*np.pi*mx.GAP**3)


def projected_rates(g,s):
    """Cross decay and exchange corrections divided by 2π, in mHz.
    
    Spatial inversion at the midpoint with parallel identical films gives G_AB=G_BA,
    so the generalized Hermitian parts reduce after the common circular projection
    to Re and Im of one complex scalar. This includes the counterrotating path.
    """
    moment=np.array([1.,1j*s])
    coeff=np.vdot(moment,g@moment)
    return 2e3*mx.HERTZ*coeff.imag, -1e3*mx.HERTZ*coeff.real


def free_green(frequency_hz,distance_um=3.):
    rho=distance_um*1e-6
    x=2*np.pi*frequency_hz*rho/mx.c
    return np.eye(2)*np.exp(1j*x)*(x*x+1j*x-1)/(4*np.pi*rho**3)


def rows(bias_list,order,nphi,distance_um=3.):
    for s in (1,-1):
        for b in bias_list:
            freq,m=branch(b,s)
            g=response_tensor(b,freq,distance_um=distance_um,order=order,nphi=nphi)
            terms=[g[0,0],g[1,1],1j*s*(g[0,1]-g[1,0])]
            cross,exchange=projected_rates(g,s)
            free_cross,free_exchange=projected_rates(free_green(freq,distance_um),s)
            row={"ms":s,"bias_mT":b,"frequency_GHz":freq/1e9,"distance_um":distance_um}
            for name,t in zip(["yy","zz","yz_zy"],terms):
                row["cross_"+name+"_mHz"]=2e3*mx.HERTZ*t.imag
                row["exchange_"+name+"_mHz"]=-1e3*mx.HERTZ*t.real
            row.update(cross_sc_mHz=cross,exchange_sc_mHz=exchange,
                       cross_free_mHz=free_cross,exchange_free_mHz=free_exchange,
                       exchange_total_mHz=exchange+free_exchange)
            yield row


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order",type=int,default=36)
    parser.add_argument("--nphi",type=int,default=192)
    parser.add_argument("--bias",type=float,nargs="+",default=[16.5,40.])
    parser.add_argument("--distance-um",type=float,default=3.)
    parser.add_argument("--range",type=float,nargs=3,metavar=("FIRST","LAST","STEP"))
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    biases=args.bias if args.range is None else np.arange(args.range[0],args.range[1]+.1*args.range[2],args.range[2])
    data=list(rows(biases,args.order,args.nphi,args.distance_um))
    stream=sys.stdout if not args.output else args.output.open("w")
    try:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    finally:
        if args.output:
            stream.close()
