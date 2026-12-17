"""Cayley-Hamilton film propagator that generated bias_scan.csv.

The calculation uses the manuscript geometry and materials (3 um gap, 200 nm Ni-like
films on Ni-conductivity substrates, z-directed moments at the midplane, 2.87 GHz).
Each wall is matched with the exact 4x4 transfer matrix of the gyrotropic film,
built from the two eigenvalue pairs of its even dispersion polynomial. The radial
integral uses 24 Gauss-Legendre nodes on each evanescent interval with endpoints
0, 0.25, 1.5, 5, 15, 48 and a separate propagating path; the angular integral uses
32 midpoints per quadrant.

calculate(B) returns (2 Im G, -Re G) in mHz for the parallel (rho = L along M),
perpendicular (rho = L normal to M) and local (rho = 0) responses: index 0, 1, 2.
Run `python3 cayley_hamilton_scan.py --out bias_scan.csv` to regenerate the archived
scan from 3 to 70 mT in steps of 0.05 mT. compare_maxwell.py is the independent check.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from scipy.constants import mu_0, epsilon_0, c, hbar, physical_constants
from functools import lru_cache
from scipy.optimize import brentq
a=2*np.pi*2.87e9*3e-6/c
freq=2.87e9
w=2*np.pi*freq
smetal=a*a*(1+1j*1.43e7/(w*epsilon_0))
m=2.00231930436256*physical_constants['Bohr magneton'][0]/np.sqrt(2)
pref=mu_0*m*m/(hbar*2*np.pi)*1e3/(4*np.pi*(3e-6)**3)
@lru_cache(None)
def grid(nq,nt):
 x,wt=roots_legendre(nq)
 # q dq/kappa = d kappa with separate propagating path, avoiding light-line singularity
 k=np.concatenate([(.5*(x+1)*(b-d)+d) for d,b in [(0,.25),(.25,1.5),(1.5,5),(5,15),(15,48)]]+[-1j*(x+1)*a/2])
 wk=np.concatenate([.5*wt*(b-d) for d,b in [(0,.25),(.25,1.5),(1.5,5),(5,15),(15,48)]]+[1j*wt*a/2])
 q=np.sqrt(a*a+k*k).real[:,None]
 theta=(np.arange(nt)+.5)*np.pi/2/nt
 return q,k[:,None],wk,theta
def calculate(bias,nq=12,nt=12,mode='polder',sigma=True):
 q,k,wk,th=grid(nq,nt)
 hs=(bias/1000*28e9/freq-.064j)
 ms=.617*28e9/freq
 d=1+hs*ms/(hs*hs-1)
 g=ms/(hs*hs-1)
 u,v=np.cos(th),-np.sin(th)
 ll=d+(1-d)*u*u;tt=d+(1-d)*v*v;lt=(1-d)*u*v
 lz=-1j*g*v;tz=1j*g*u
 if mode=='scalar':
  h=np.sqrt(bias/1000*(bias/1000+.617))*28e9/freq-.064j
  d=1+ms*h/(h*h-1); ll=tt=d; lt=lz=tz=0
 s=smetal if sigma else a*a
 # In local basis l,t,z; p=(E_l/(ia),E_t/(ia),Z0H_l,Z0H_t).
 # A propagates along positive z. z inversion takes gyrotropic elements to opposite sign.
 D=np.sqrt(q*q-s+0j); hsub=np.zeros((q.size,1,2,2),complex)
 hsub[...,0,1]=D;hsub[...,1,0]=s/D
 hv=hsub.copy();hv[...,0,1]=k;hv[...,1,0]=a*a/k
 I=np.eye(4)
 def reflect(sign):
  r=lz*sign;t=tz*sign
  A=np.zeros((q.size,th.size,4,4),complex)
  A[...,0,1]=t*1j*q/d;A[...,0,2]=lt+t*r/d; A[...,0,3]=tt+t*t/d-q*q/s
  A[...,1,1]=-r*1j*q/d;A[...,1,2]=-ll-r*r/d;A[...,1,3]=-lt-r*t/d
  A[...,2,1]=s-q*q/d;A[...,2,2]=1j*q*r/d;A[...,2,3]=1j*q*t/d
  A[...,3,0]=-s
  # even dispersion polynomial: use Cayley-Hamilton transfer matrix with exact eigenvalue functions.
  A2=A@A
  tr=np.trace(A2,axis1=-1,axis2=-2)/2
  det=np.linalg.det(A)
  disc=np.sqrt(tr*tr-4*det)
  z1=(tr+disc)/2;z2=(tr-disc)/2
  def ff(z):
   l=np.sqrt(z)
   return np.cosh(l/15),np.sinh(l/15)/l
  v1,w1=ff(z1);v2,w2=ff(z2)
  if mode=='scalar':
   P=I*v1[...,None,None]+w1[...,None,None]*A
  else:
   proj=(A2-z2[...,None,None]*I)/disc[...,None,None]
   P=v2[...,None,None]*I+w2[...,None,None]*A+proj@((v1-v2)[...,None,None]*I+(w1-w2)[...,None,None]*A)
  F=P[...,2:,:]-hsub@P[...,:2,:]
  X=F[...,:2];Y=F[...,2:]@hv
  return np.linalg.solve(X-Y,-X-Y)
 rt=reflect(1)*np.exp(-k)[...,None,None];rb=reflect(-1)*np.exp(-k)[...,None,None]
 e=np.array([0.,1.])
 down=np.linalg.solve(np.eye(2)-rt@rb,((rt@(np.eye(2)+rb))@e)[...,None])[...,0]
 up=rb@(e+down)[...,None]
 S=up[...,1,0]+down[...,1]
 base=wk[:,None]*q*q*S
 v=(np.stack([(base*np.cos(q*np.cos(th))).sum(),(base*np.cos(q*np.sin(th))).sum(),base.sum()])/nt)*pref
 return 2*v.imag,-v.real

COLUMNS = ("B_mT,scalar_cross_mHz,scalar_exchange_mHz,parallel_cross_mHz,"
           "parallel_exchange_mHz,perpendicular_cross_mHz,perpendicular_exchange_mHz,"
           "scalar_local_decay_mHz,tensor_local_decay_mHz")


def scan_row(b):
    tg, to = calculate(b, 24, 32)
    sg, so = calculate(b, 24, 32, mode='scalar')
    return [b, sg[0], so[0], tg[0], to[0], tg[1], to[1], sg[2], tg[2]]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'bias_scan.csv')
    args = parser.parse_args()
    data = np.array([scan_row(b) for b in np.linspace(3, 70, 1341)])
    np.savetxt(args.out, data, delimiter=',', fmt='%.10g', header=COLUMNS, comments='')


if __name__ == '__main__':
    main()
