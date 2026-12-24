"""Reproduce manuscript's iid planar disk model. Distances um, frequencies Hz."""
import numpy as np,sys
from pathlib import Path
from scipy.spatial.distance import pdist,squareform
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'referee_checks'))
from intra_exchange import J_PARALLEL_HZ,uniform_points
def make(seed=12345,n=1000):
    rng=np.random.default_rng(seed)
    xy=np.vstack([uniform_points(rng,n,2,3.)+[x,0] for x in (-1.5,1.5)])
    r=pdist(xy)
    u=pdist(xy[:,:1])/r
    J=squareform(J_PARALLEL_HZ*(3/r)**3*(3*u**2-1)/2)
    drives=np.ones((2*n,2))/np.sqrt(2*n)
    drives[n:,1]*=-1
    return xy,J,drives
if __name__=='__main__':
    from scipy.linalg import eigh
    import time
    for seed in range(12345,12355):
        t=time.time()
        xy,J,D=make(seed)
        e,V=eigh(J,driver='evd')
        w=(V.T@D)**2
        print(seed,round(time.time()-t,2),round(1e3*pdist(xy).min(),3),e[0],e[-1],1/(w*w).sum(axis=0),e[w.argmax(axis=0)],flush=True)
