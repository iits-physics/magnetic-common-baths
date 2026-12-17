"""Local tensor Maxwell calculation in the manuscript geometry, using SI units."""
import argparse
import csv
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.constants import c, epsilon_0, hbar

FREQUENCY = 2.87e9
OMEGA = 2 * np.pi * FREQUENCY
GAP = 3e-6
THICKNESS = 200e-9
A = OMEGA * GAP / c
MS = 0.617
ALPHA = 0.064
CONDUCTIVITY = 1.43e7
EPS = 1 + 1j * CONDUCTIVITY / (epsilon_0 * OMEGA)
HERTZ = 4e-7*np.pi * (2.00231930436256*9.2740100783e-24)**2 / (2*hbar*2*np.pi)
OUT = Path(__file__).resolve().parent


def permeability(bias_mT, phi, model):
    """Permeability in (u,v,z), u along in-plane wave vector, M along lab x."""
    b = bias_mT * .001
    h = b * 28e9 / FREQUENCY - 1j*ALPHA
    m = MS * 28e9 / FREQUENCY
    if model == "scalar":
        k = np.sqrt(b*(b+MS))*28e9/FREQUENCY - 1j*ALPHA
        return np.broadcast_to((1 + m*k/(k*k-1))*np.eye(3), (len(phi),3,3))
    diagonal = 1 + m*h/(h*h-1)
    gyrotropy = m/(h*h-1)
    su, cv = np.sin(phi), np.cos(phi)
    tensor = np.zeros((len(phi),3,3),dtype=complex)
    tensor[:,0,0] = cv*cv + diagonal*su*su
    tensor[:,1,1] = su*su + diagonal*cv*cv
    tensor[:,0,1] = tensor[:,1,0] = (diagonal-1)*su*cv
    tensor[:,2,2] = diagonal
    tensor[:,0,2] = -1j*gyrotropy*su
    tensor[:,1,2] = -1j*gyrotropy*cv
    tensor[:,2,0] = -tensor[:,0,2]
    tensor[:,2,1] = -tensor[:,1,2]
    return tensor


def maxwell_matrix(q, tensor):
    """dY/d(z/L)=iDY, Y=(E_u/a,E_v/a,Z0 H_u,Z0 H_v), a=k0 L."""
    q = q[:,None]
    d = np.zeros((len(q),len(tensor),4,4),complex)
    mt = np.moveaxis(tensor,0,-1)
    zz = mt[2,2]
    for row, j, sign in [(0,1,1),(1,0,-1)]:
        d[:,:,row,1] = sign*mt[j,2]*q/zz
        for col in (0,1):
            d[:,:,row,col+2] = sign*(mt[j,col]-mt[j,2]*mt[2,col]/zz)
    d[:,:,0,3] -= q*q/(A*A*EPS)
    d[:,:,2,1] = q*q/zz-A*A*EPS
    d[:,:,2,2] = -q*mt[2,0]/zz
    d[:,:,2,3] = -q*mt[2,1]/zz
    d[:,:,3,0] = A*A*EPS
    return d


def isotropic_modes(kz, eps):
    """Columns = TE (E_v/a=1) and TM (E_u/a=1), same axes for both signs."""
    modes = np.zeros((len(kz),1,4,2),complex)
    modes[:,0,0,1] = modes[:,0,1,0] = 1
    modes[:,0,2,0] = -kz
    modes[:,0,3,1] = A*A*eps/kz
    return modes


def film_reflections(q, kz, tensor):
    """Match both interfaces in lab axes; top substrate outgoing +z, bottom -z."""
    d = maxwell_matrix(q,tensor)
    # Spectral propagation only inside a single finite film, thickness/gap = 1/15.
    eigen, vec = np.linalg.eig(d)
    inv = np.linalg.inv(vec)
    skz = np.sqrt(A*A*EPS-q*q+0j)
    r = []
    for sign in (1,-1):
        # Trace outgoing substrate modes to the film/gap boundary.
        prop = (vec*np.exp(-sign*1j*eigen*THICKNESS/GAP)[...,None,:])@inv
        outgoing = prop@isotropic_modes(sign*skz,EPS)
        vacuum = isotropic_modes(sign*kz,1)
        reflected = np.broadcast_to(isotropic_modes(-sign*kz,1),outgoing.shape)
        scattering = np.linalg.solve(np.concatenate((outgoing,-reflected),axis=-1),
                                     np.broadcast_to(vacuum,outgoing.shape))
        r.append(scattering[...,2:,:])
    return tuple(r)


def nodes(n,lo,hi):
    x,w = leggauss(n)
    return lo+(x+1)*(hi-lo)/2, w*(hi-lo)/2


def grid(order,nphi,cutoff=64.):
    """Integrate in kzL (propagating) or |kz|L (evanescent) to remove light-line singularity."""
    x, w = nodes(order,0,A)
    kz = [x]
    q = [np.sqrt((A-x)*(A+x))]
    wq = [1j*w*q[0]**2]
    edges = [0,2,5,10,20,40,cutoff]
    for lo,hi in zip(edges,edges[1:]):
        y,wy = nodes(order,lo,hi)
        qev = np.hypot(A,y)
        kz.append(1j*y)
        q.append(qev)
        wq.append(wy*qev*qev)
    phi = np.arange(nphi)*2*np.pi/nphi
    return np.concatenate(q),np.concatenate(kz),np.concatenate(wq),phi


def response(bias_mT,g,model="tensor",separations=(1.,)):
    q,kz,w,phi = g
    top,bottom = film_reflections(q,kz,permeability(bias_mT,phi,model))
    s = np.exp(1j*kz)[:,None,None,None]
    st,sb = s*top,s*bottom
    seed = np.array([[1.],[0.]])
    up = np.linalg.solve(np.eye(2)-sb@st,sb@(seed+st@seed))
    down = st@(seed+up)
    # z-directed source emits equal TE E_v in both directions; H_z=q E_v/a.
    amplitude = (down+up)[...,0,0]
    result = {}
    for rho in separations:
        for angle, direction in [(0.,'parallel'),(np.pi/2,'perpendicular')]:
            phase = np.exp(1j*rho*q[:,None]*np.cos(phi-angle))
            green = np.sum(w*np.mean(phase*amplitude,axis=1))/(4*np.pi*GAP**3)
            result[rho,direction] = (2e3*HERTZ*green.imag,-1e3*HERTZ*green.real)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--order',type=int,default=24)
    parser.add_argument('--nphi',type=int,default=96)
    parser.add_argument('--bias',type=float,nargs='+',default=[8,16.5,40])
    parser.add_argument('--range',type=float,nargs=3,metavar=('START','END','STEP'))
    parser.add_argument('--model',choices=['scalar','tensor'],default='tensor')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    bias=args.bias if args.range is None else np.arange(args.range[0],args.range[1]+.1*args.range[2],args.range[2])
    g=grid(args.order,args.nphi)
    rows=[]
    for b in bias:
        result=response(b,g,args.model,separations=(0.,1.))
        rows.append([b,result[0.,'parallel'][0],*result[1.,'parallel'],*result[1.,'perpendicular']])
    names=['bias_mT','local_gamma_mHz','parallel_cross_gamma_mHz','parallel_exchange_mHz',
           'perpendicular_cross_gamma_mHz','perpendicular_exchange_mHz']
    if args.out:
        with args.out.open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(names);writer.writerows(rows)
    else:
        print(names);print(np.array(rows))


if __name__=='__main__':
    main()
