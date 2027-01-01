"""7.2 um, moment y-i z. Fixed-frequency scans, units GHz, mT, microHz.
Run in this directory using python3 -B sweep.py.
"""
from pathlib import Path
import sys,csv
from functools import lru_cache
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'nv_following'))
import circular_response as cr
initial=cr.branch(16.5,-1)[0]/1e9
scale=2e6*cr.mx.HERTZ
m=np.array([1.,-1j])
@lru_cache(64)
def kernels(f,g,n,p):
    """At f GHz, evaluate both wall responses with permeability at g GHz.

    Use g=f except in the diagnostic table controls.csv. The two kernels
    share the same source and receiver. Inversion and reflection about the
    yz plane reduce the parallel geometry to one angular quadrant.
    """
    grid,_,match,a=cr.local_solver(f*1e9)
    mu=cr.local_solver(g*1e9)[1]
    q,k,w,phi=grid(n,p)
    phi=phi[:p//4+1]
    u=np.sin(phi);v=np.cos(phi)
    z=k[:,None]
    phase=np.cos(2.4*q[:,None]*v)
    phase[:,[0,-1]]*=.5  # Half weights at the two quadrant endpoints.
    weight=scale/(np.pi*p*cr.mx.GAP**3)*(w/q**2)[:,None]*phase
    def src(t):return np.stack([-t*u-1j*q[:,None],t*v],-1)[...,None]
    def rec(t,y):return (-t*u+1j*q[:,None])*y[...,0,0]+a*a/t*v*y[...,1,0]
    def calc(b):
        rt,rb=[np.exp(1j*k)[:,None,None,None]*r for r in match(q,k,mu(b,phi,'tensor'))]
        up0=rb@src(-z);dn0=rt@src(z)
        up=np.linalg.solve(np.eye(2)-rb@rt,up0+rb@dn0)
        dn=dn0+rt@up
        def val(s,t):return np.sum(weight*(rec(z,s)+rec(-z,t))).imag
        return val(up,dn),val(up0,dn0)
    return calc
def C(b,f,n=18,p=112,g=None):
    return kernels(f,f if g is None else g,n,p)(b)[0]
def write(name,cols,rows):
    with open(name+'.csv','w',newline='') as file:
        w=csv.writer(file,lineterminator="\n");w.writerow(cols.split());w.writerows(rows)
def sweep():
    bs=np.arange(16.5,40.01,.5)
    fs=np.unique(np.r_[np.arange(1650,2510,10)/1000,initial,1.749,2.408])
    rows=[]
    for f in fs:
        for b in bs:
            a,v=kernels(f,f,14,96)(b)
            rows.append([f,b,a,v,a-v])
        if round(f*1000)%100==0:print(f,flush=True)
    write('sweep','GHz mT full_uHz first_uHz multi_uHz',rows)
if __name__=='__main__':sweep()
