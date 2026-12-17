"""Dipole-exchange film reflection for identical free or pinned spins at both interfaces.

SI fields. The eight variables are E_u/a,E_v/a,Z0 H_u,Z0 H_v,
Z0 m_y,Z0 m_z and their last two derivatives with respect to z/L.
Tangential Maxwell fields are continuous; free spins have zero normal
derivative, pinned spins zero transverse magnetization. Both use bulk
exchange with no additional surface torque.
"""
import numpy as np
from scipy.constants import c, epsilon_0, mu_0

def film_walls(q, kz, phi, bias_mT, frequency, stiffness=8.2e-12, boundary="free"):
    gap, thickness, ms, alpha, gamma = 3e-6, 200e-9, .617, .064, 28e9
    a = 2*np.pi*frequency*gap/c
    eps = 1+1j*1.43e7/(epsilon_0*2*np.pi*frequency)
    lam = 2*stiffness/(ms/mu_0)*gamma/frequency/gap**2
    magnet = ms*gamma/frequency
    q = np.asarray(q)[:,None]
    phi = np.asarray(phi)[None,:]
    su, cv = np.sin(phi), np.cos(phi)
    h = bias_mT*.001*gamma/frequency-1j*alpha+lam*q*q
    d = np.zeros((q.size,phi.size,8,8),complex)
    d[...,0,3] = 1j*(1-q*q/(a*a*eps))
    d[...,0,4] = 1j*cv
    d[...,1,2] = -1j
    d[...,1,4] = -1j*su
    d[...,2,1] = 1j*(q*q-a*a*eps)
    d[...,2,5] = -1j*q
    d[...,3,0] = 1j*a*a*eps
    d[...,4,6] = d[...,5,7] = 1
    d[...,6,2] = -magnet*su/lam
    d[...,6,3] = -magnet*cv/lam
    d[...,6,4] = h/lam
    d[...,6,5] = 1j/lam
    d[...,7,1] = -magnet*q/lam
    d[...,7,4] = -1j/lam
    d[...,7,5] = (h+magnet)/lam
    vals, vec = np.linalg.eig(d)
    def modes(p, dielectric):
        w = np.zeros((q.size,1,4,2),complex)
        w[...,0,1] = w[...,1,0] = 1
        w[...,2,0] = -p[:,None]
        w[...,3,1] = (a*a*dielectric/p)[:,None]
        return w
    constraints = {'free':slice(6,8),'pinned':slice(4,6)}[boundary]
    result = []
    for sign in (1,-1):
        decay = vals*sign*thickness/gap
        offset = np.maximum(0,decay.real)
        inner = vec*np.exp(-offset)[...,None,:]
        outer = vec*np.exp(decay-offset)[...,None,:]
        matrix = np.zeros((*d.shape[:2],12,12),complex)
        matrix[...,:4,:8] = inner[...,:4,:]
        matrix[...,:4,8:10] = -modes(-sign*kz,1)
        matrix[...,4:8,:8] = outer[...,:4,:]
        matrix[...,4:8,10:] = -modes(sign*np.sqrt(a*a*eps-q[:,0]**2),eps)
        matrix[...,8:10,:8] = inner[...,constraints,:]
        matrix[...,10:,:8] = outer[...,constraints,:]
        rhs = np.zeros((*d.shape[:2],12,2),complex)
        rhs[...,:4,:] = modes(sign*kz,1)
        result.append(np.linalg.solve(matrix,rhs)[...,8:10,:])
    return tuple(result)
