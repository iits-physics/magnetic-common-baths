"""Locate the lower tangency and the upper endpoint, then refine individual crossings."""
import numpy as np
from scipy.optimize import brentq, root, minimize_scalar
from sweep import C, kernels, initial, write
def find(b,f=1.90):return C(b,f,24,160)
def bounds(n,p):
 def v(b,f):return C(b,f,n,p)
 h=.005
 def fold(x):
    b,f=x
    return v(b,f),(v(b+h,f)-v(b-h,f))/(2*h)
 res=root(fold,[25.23,1.77507],tol=1e-9)
 assert np.max(np.abs(res.fun))<1e-7
 b,f=res.x
 upper=brentq(lambda fr:v(40,fr),2,2.1)
 return n,p,f,b,upper
if __name__=='__main__':
 rows=[]
 for b in (16.5,28.5,40.):
    for f in (1.9,initial):
        for g in (1.9,initial):
            a,v=kernels(f,g,28,192)(b)
            rows.append([b,f,g,a,v,a-v]);print(rows[-1],flush=True)
 write('controls','mT Maxwell_GHz Polder_GHz full_uHz first_uHz multi_uHz',rows)
 rows=[bounds(*g) for g in [(16,112),(26,176),(36,240)]]
 print(rows,flush=True)
 write('bounds','radial angular lower_GHz tangent_mT upper_GHz',rows)
 rows=[]
 for f in [1.749,1.775,1.776,1.8,1.85,1.9,1.95,2,2.02,2.03,2.1,2.2,2.3,initial,2.408]:
    fun=lambda b:find(b,f)
    y=minimize_scalar(fun,method='bounded',bounds=(16.5,40),options={'xatol':.00005})
    l=brentq(fun,16.5,y.x) if y.fun<0 else ''
    r=brentq(fun,y.x,65) if y.fun<0 and fun(65)>0 else ''
    vals=[f,l,r,y.x,y.fun,fun(16.5),fun(40)]
    rows.append(vals);print(vals,flush=True)
 write('examples','GHz first_mT second_if_below_65_mT min_in_window_mT min_uHz start_uHz end_uHz',rows)
