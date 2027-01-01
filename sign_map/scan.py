"""Sign of the scattering contribution to cross decay, in mHz.

Use axial symmetry under x-reflection and inversion through the midplane
point to reduce the angular quadrature. Integrate the full reflected field
and the independent-wall response on the same radial and angular grids.
"""
import csv
from scipy.interpolate import CubicSpline
import sys
from pathlib import Path
import numpy as np
from scipy.special import j0
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'nv_following'))
import circular_response as cr
mx=cr.mx
B=np.arange(3,70.01,.5)
X=np.linspace(.5,4,351)
@lru_cache(3)
def phase(n,p):
    """Reuse spatial phase factors only for the fixed 2.87 GHz probe."""
    q,k,w,f=mx.grid(n,p)
    return np.cos(np.outer((q[:,None]*np.cos(f[:p//4+1])).ravel(),X))
def row(b,s=0,n=28,p=192,sigma=1,alpha=.064,x=None,bands=False,fixed=False):
    """Return first returns, full, orientation average and perpendicular values.

    b is the bias in mT, s is 0 (normal), +1 or -1 (upper or lower NV).
    sigma scales both conductivities. x is the separation divided by the gap.
    """
    # Inversion and x reflection preserve axial M and the projected moment.
    freq,m=cr.branch(b,s) if s else (mx.FREQUENCY,np.array([0,1]))
    if fixed: freq=mx.FREQUENCY
    grid,mu,match,a=cr.local_solver(freq,mx.CONDUCTIVITY*sigma)
    mu.__globals__['ALPHA']=alpha
    q,k,w,f=grid(n,p)
    f=f[:p//4+1]
    weight=np.full(len(f),4./p);weight[[0,-1]]/=2
    rt,rb=[np.exp(1j*k)[:,None,None,None]*v for v in match(q,k,mu(b,f,'tensor'))]
    z=k[:,None]; u=np.sin(f);v=np.cos(f)
    def src(t):
        return np.stack([q[:,None]*m[1]-t*u*m[0],t*v*m[0]],-1)[...,None]
    def rec(t,y):
        return (q[:,None]*m[1].conjugate()-t*u*m[0])*y[...,0,0]+a*a/t*v*m[0]*y[...,1,0]
    up0=rb@src(-z);dn0=rt@src(z)
    up=np.linalg.solve(np.eye(2)-rb@rt,up0+rb@dn0)
    dn=dn0+rt@up
    g=np.array([rec(z,up0)+rec(-z,dn0),rec(z,up)+rec(-z,dn)])
    h=(g*(w/q**2)[:,None]).imag*weight*2e3*mx.HERTZ/(4*np.pi*mx.GAP**3)
    if x is None and not s:
        x=X
        c=phase(n,p)
    else:
        if x is None: x=X
        c=np.cos(np.outer((q[:,None]*v).ravel(),x))
    if bands:
        return np.einsum("ijqk,jqkl->ijl",h.reshape(2,7,n,len(f)),c.reshape(7,n,len(f),-1))
    return np.vstack([h.reshape(2,-1)@c,h[1].sum(1)@j0(np.outer(q,x)),h[1].reshape(-1)@np.cos(np.outer((q[:,None]*u).ravel(),x))])


def zeros(values):
    return np.sort(CubicSpline(X, values).roots(extrapolate=False))


def regenerate():
    """Recompute every entry of the three sign-map tables."""
    with (open("maps.csv", "w", newline="") as maps,
          open("boundaries.csv", "w", newline="") as contours,
          open("checks.csv", "w", newline="") as checks):
        data, boundary, check = [csv.writer(f, lineterminator="\n")
                                 for f in (maps, contours, checks)]
        data.writerow(["probe","B_mT","rho_over_L","first_mHz","full_mHz",
                       "later_mHz","angle_avg_mHz","perpendicular_mHz"])
        boundary.writerow(["probe","B_mT","type","rho_over_L"])
        check.writerow(["case","B_mT","max_abs_mHz","min_full_mHz",
                        "zeros_refined_x","max_root_shift"])
        for name, s, sigma in (("zz",0,1), ("double",0,2), ("plus",1,1), ("minus",-1,1)):
            print("Computing", name, flush=True)
            for b in B:
                base = row(b, s, sigma=sigma)
                for x, (first, full, mean, perp) in zip(X, base.T):
                    data.writerow([name,b,x,first,full,full-first,mean,perp])
                for kind, values in zip(("first","full","average","perpendicular"), base):
                    for x in zeros(values):
                        boundary.writerow([name,b,kind,x])
                if b in (3,8,16.5,19.5,25.5,40,50,60,70):
                    fine = row(b, s, 44, 320, sigma)
                    roots = zeros(fine[1])
                    shift = max(abs(roots - zeros(base[1])), default=0.)
                    error = np.max(abs(fine-base))
                    check.writerow([name,b,error,min(fine[1]),roots.tolist(),shift])
                    np.testing.assert_allclose(error, 0, atol=1e-7)
                    np.testing.assert_allclose(shift, 0, atol=2e-6)


if __name__ == "__main__":
    regenerate()
