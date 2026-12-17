"""Independent scalar Fresnel/Bessel benchmark plus matrix, frequency and quadrature checks."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad_vec
from scipy.special import jv
from circular_response import branch, free_green, mx, projected_rates, response_tensor

OUT=Path(__file__).resolve().parent


def scalar_fresnel(bias_mT,frequency_hz,distance_um):
    a=2*np.pi*frequency_hz*mx.GAP/mx.c
    eps=1+1j*mx.CONDUCTIVITY/(2*np.pi*frequency_hz*mx.epsilon_0)
    b=bias_mT*1e-3
    h=28e9*np.sqrt(b*(b+mx.MS))/frequency_hz-1j*mx.ALPHA
    mu=1+mx.MS*28e9/frequency_hz*h/(h*h-1)
    def integrand(t,prop):
        kz=t if prop else 1j*t
        q=np.sqrt(max(0.,a*a-t*t)) if prop else np.hypot(a,t)
        kf=np.sqrt(a*a*eps*mu-q*q+0j)
        ks=np.sqrt(a*a*eps-q*q+0j)
        def slab(yvac,yfilm,ysub):
            f=(yvac-yfilm)/(yvac+yfilm)
            r=(yfilm-ysub)/(yfilm+ysub)*np.exp(2j*kf*mx.THICKNESS/mx.GAP)
            return np.exp(1j*kz)*(f+r)/(1+f*r)
        rs=slab(kz,kf/mu,ks)
        rp=slab(1/kz,eps/kf,eps/ks)
        x=q*distance_um*1e-6/mx.GAP
        j0,j2=jv(0,x),jv(2,x)
        yy=-kz*kz*(j0+j2)*rs/(1+rs)-a*a*(j0-j2)*rp/(1+rp)
        zz=2*q*q*j0*rs/(1-rs)
        return (1j if prop else 1)*np.array([yy,zz])
    diag=quad_vec(lambda t:integrand(t,True),0,a)[0]+quad_vec(lambda t:integrand(t,False),0,64)[0]
    return np.diag(diag)/(4*np.pi*mx.GAP**3)


def verify():
    errors=[]
    for b in (16.5,40.):
        for s in (1,-1):
            f,m=branch(b,s)
            g=response_tensor(b,f)
            ref=response_tensor(b,f,order=48,nphi=288)
            back=response_tensor(b,f,distance_um=-3)
            gf=free_green(f)
            identity=(np.vdot(m,((g+back.conj().T)/2)@m),
                      np.vdot(m,((g-back.conj().T)/(2j))@m))
            proj=np.vdot(m,g@m)
            # The scalar slab has an independently integrable yy including TM.
            gs=response_tensor(b,f,model="scalar")
            expected=scalar_fresnel(b,f,3.)
            free_pair=projected_rates(gf,s)
            f0=2e3*mx.HERTZ/(4*np.pi*(3e-6)**3)
            errors.append(dict(ms=s,bias_mT=b,
                scalar_max_relative=float(abs(gs-expected).max()/abs(expected).max()),
                projected_generalized_parts_relative=float(max(abs(identity[0]-proj.real),abs(identity[1]-proj.imag))/abs(proj)),
                inversion_max_relative=float(abs(g-back).max()/abs(g).max()),
                quadrature_max_absolute_mHz=float(abs(np.subtract(projected_rates(g,s),projected_rates(ref,s))).max()),
                free_exchange_quasistatic_relative=float(abs(free_pair[1]-f0)/f0)))
    assert max(r["scalar_max_relative"] for r in errors)<1e-6
    assert max(r["inversion_max_relative"] for r in errors)<1e-9
    assert max(r["projected_generalized_parts_relative"] for r in errors)<1e-9
    assert max(r["quadrature_max_absolute_mHz"] for r in errors)<1e-6
    assert max(r["free_exchange_quasistatic_relative"] for r in errors)<1e-6
    return errors


if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
