"""Midplane scattering kernels for the two aligned NV disks. Distances in µm, rates in Hz.

Run python3 -B kernel.py to regenerate all tables and check the Fourier sum.
The diagonal local exchange shift is a common offset and is omitted.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import pdist, squareform
from scipy.special import j1

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'nv_following'))
from circular_response import branch, local_solver, mx

STEP=0.02
def wave(s,b,order=36,nphi=192):
    """Return kx,ky and the full complex contracted response weight in Hz."""
    f,_=branch(b,s)
    grid,mu,match,a=local_solver(f)
    q,kz,w,phi=grid(order,nphi)
    top,bottom=match(q,kz,mu(b,phi,'tensor'))
    phase=np.exp(1j*kz)[:,None,None,None]
    t,r=phase*top, phase*bottom
    sn,cs=np.sin(phi),np.cos(phi)
    k,Q=kz[:,None],q[:,None]
    def launch(z):
        return np.stack((1j*s*Q-z*sn,z*cs),axis=-1)[...,None]
    up=np.linalg.solve(np.eye(2)-r@t,r@(launch(-k)+t@launch(k)))
    down=t@(launch(k)+up)
    d=up-down
    projection=(-k*sn*d[...,0,0]+a*a/k*cs*d[...,1,0]
                -1j*s*Q*(up+down)[...,0,0])
    weight=projection*(w/q**2)[:,None]*(mx.HERTZ/(4*np.pi*mx.GAP**3*nphi))
    return Q*cs*1e-6/mx.GAP,Q*sn*1e-6/mx.GAP,weight

def path(s,b):
    return HERE/f'kernel_{s:+d}_{float(b):g}.npz'

def table(s,b):
    p=path(s,b)
    if p.exists():
        with np.load(p) as data:
            assert data['step']==STEP
            return data['response']
    kx,ky,z=wave(s,b)
    # Reflection in yz leaves M and the circular projector invariant. Inversion
    # through the pair center also preserves both, so all odd terms integrate out.
    # Fold the four azimuthal quadrants, including grid points on the axes.
    n=z.shape[1]
    cols=np.arange(n//4+1)
    folded=sum(z[:,(sign*cols+start)%n] for sign in [-1,1] for start in [0,n//2])
    folded[:,[0,-1]]*=.5
    x=STEP*np.arange(321)
    y=STEP*np.arange(171)
    cx=np.cos(x[:,None]*kx[:,cols].ravel())
    cy=np.cos(y[:,None]*ky[:,cols].ravel())
    g=(cx*folded.ravel())@cy.T
    import tempfile
    with tempfile.NamedTemporaryFile(dir=HERE,suffix='.npz',delete=False) as temp:
        np.savez(temp,step=STEP,response=g)
    Path(temp.name).replace(p)
    return g

def lookup(g,xy):
    """Mirror at zero. Upper limits are padded beyond the disks by 0.4 µm."""
    if np.max(np.abs(xy)/np.array([[6.],[3.]]))>1.0000001:
        raise ValueError('Disks exceed the 6 x 3 um displacement domain.')
    return map_coordinates(g,np.abs(xy)/STEP,order=5,mode='mirror')

def matrices(xy_um,s,b):
    """Return (J_sc, Gamma_sc) in Hz, xy_um is an N x 2 position array."""
    xy_um=np.asarray(xy_um)
    g=table(s,b)
    delta=np.array([pdist(xy_um[:,j:j+1]) for j in range(2)])
    val=lookup(g,delta)
    j=squareform(-val.real)
    gamma=squareform(2*val.imag)
    np.fill_diagonal(gamma,2*g[0,0].imag)
    return j,gamma

def main():
    archive=np.loadtxt(HERE.parent/'nv_disk_average'/'disk_average.csv',delimiter=',',skiprows=1)
    rng=np.random.default_rng(753)
    xy=np.column_stack((rng.uniform(-6,6,64),rng.uniform(-3,3,64)))
    xy=np.vstack((xy,[[0,0],[3,0],[6,0],[0,3],[.001,.002],[2,-2]]))
    for s in (1,-1):
        averages=[]
        for b in (16.5,40.):
            g=table(s,b)
            kx,ky,z=wave(s,b,48,288)
            exact=np.array([np.sum(z*np.exp(1j*(x*kx+y*ky))) for x,y in xy])
            error=np.max(np.abs(exact-lookup(g,xy.T)))
            print(s,b,'maximum complex response error (Hz)',error,flush=True)
            assert error<1e-10
            x=archive[:,0,None]*.5*np.hypot(kx[:,0],ky[:,0])
            disk=np.divide(2*j1(x),x,out=np.ones_like(x),where=x!=0)
            avg=disk**2@np.sum(z*np.exp(3j*kx),axis=1)
            averages.append(2000*np.column_stack((2*avg.imag,-avg.real)))
        ref=archive[:,1:3] if s==1 else archive[:,3:]
        err=np.max(np.abs(averages[1]-averages[0]-ref))
        print(s,'disk projection error (Hz)',err,flush=True)
        assert err<1e-8

if __name__=='__main__':
    main()
