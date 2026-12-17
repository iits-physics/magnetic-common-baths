"""Fixed 2.87 GHz, 6 µm, zz cross decay with exchange stiffness (mHz).

Use a [2/2] Padé propagator with QR reorthogonalization. Compare each
zero with the film eigenmode solver using the same boundary conditions.
"""
from functools import partial
from pathlib import Path
import sys

import numpy as np
from scipy.constants import mu_0
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nv_following"))
from circular_response import mx as m, response_tensor
from exchange_walls import film_walls


def alternate(bias,bc,n=10,nphi=10,slices=20):
    # For this geometry, the zz integral reduces to a quadrant average.
    q,p,w,_ = m.grid(n,nphi)
    phi=(np.arange(nphi)+.5)*np.pi/(2*nphi)
    q=q[:,None]
    p=p[:,None]
    a=m.A
    e=a*a*m.EPS
    g=28e9/m.FREQUENCY
    ms=m.MS*g
    lam=2*8.2e-12*g*mu_0/(m.MS*m.GAP**2)
    y=np.sin(phi)
    x=np.cos(phi)
    h=g*bias*1e-3-1j*m.ALPHA+lam*q*q
    # tangential E, H and transverse magnetic moments, slopes scaled for stability
    def rhs(vec):
        u,v,l,t,my,mz,dy,dz=vec
        z=q*v-mz
        return [1j*((1-q*q/e)*t+x*my), -1j*(l+y*my),1j*(q*z-e*v),1j*e*u,
                dy/np.sqrt(lam),dz/np.sqrt(lam),
                (h*my+1j*mz-ms*(y*l+x*t))/np.sqrt(lam),
                (h*mz-1j*my-ms*z)/np.sqrt(lam)]
    shape=(q.size,nphi)
    A=np.stack([np.stack(np.broadcast_arrays(*rhs(row),np.zeros(shape))[:8],axis=-1) for row in np.eye(8)],axis=-1)
    def waves(k,eps):
        mat=np.zeros((q.size,1,4,2),complex)
        mat[...,1,0]=mat[...,0,1]=1
        mat[...,2,0]=-k
        mat[...,3,1]=a*a*eps/k
        return mat
    wall=[]
    for sign in (1,-1):
        U=np.zeros((*shape,8,4),complex)
        U[...,:4,:2]=waves(sign*np.sqrt(e-q*q),m.EPS)
        # At the back interface the two unconstrained components are
        # (my,mz) for free spins and their slopes for pinned spins.
        idx={'free':4, 'pinned':6}[bc]
        U[...,idx:idx+2,2:]=np.eye(2)
        dt=-sign*m.THICKNESS/m.GAP/slices
        H=dt*A
        K=np.eye(8)+H@H/12
        step=np.linalg.solve(K-H/2,K+H/2)
        for it in range(slices):
            U=np.linalg.qr(step@U)[0]
        # Match both gap modes while setting the complementary pair
        # of components to zero at the front interface.
        j=10-idx
        matching=np.zeros((*shape,6,6),complex)
        matching[...,:4,:4]=U[...,:4,:]
        matching[...,4:,:4]=U[...,j:j+2,:]
        matching[...,:4,4:]=-waves(-sign*p,1)
        inc=np.zeros((*shape,6,2),complex)
        inc[...,:4,:]=waves(sign*p,1)
        wall.append(np.linalg.solve(matching,inc)[...,4:,:]*np.exp(1j*p)[...,None,None])
    top,bot=wall
    b=np.array([[1.],[0.]])
    down=np.linalg.solve(np.eye(2)-top@bot,top@(b+bot@b))
    up=bot@(b+down)
    amp=((up+down)[...,0,0]*np.cos(2*q*x)).mean(axis=1)
    return 2e3*m.HERTZ*(amp@w).imag/(4*np.pi*m.GAP**3)

def eigenmode(bias, bc):
    wall = partial(film_walls, boundary=bc)
    g = response_tensor(bias, m.FREQUENCY, 6., 24, 64, reflection=wall)
    return 2e3*m.HERTZ*g[1, 1].imag


if __name__ == "__main__":
    for bc in ("free", "pinned"):
        roots = []
        for params in [(12,12,20), (20,24,48)]:
            def rate(bias):
                return alternate(bias, bc, *params)
            root = brentq(rate, 10., 25., xtol=1e-7)
            roots.append(root)
            print(bc, params, "root (mT)", root, "rates at 16.5 and 40 mT (mHz)",
                  rate(16.5), rate(40.), flush=True)
        residual = eigenmode(roots[-1], bc)
        print(bc, "eigenmode residual at refined zero (mHz)", residual, flush=True)
        assert abs(roots[1]-roots[0]) < 1e-3
        assert abs(residual) < 1e-6
