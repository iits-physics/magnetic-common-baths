"""All eigenmodes and pole residues of two independent NV disks, in Hz."""
from geometry import make,root
from kernel import matrices,branch,mx
from scipy.linalg import eig,solve
import numpy as np,sys,time

def run(seed,s):
    xy,J,D=make(seed)
    if s == 1:  # One writer when both branches run concurrently.
        np.savetxt(root/f'xy{seed}.csv',xy,delimiter=',',header='x_um,y_um')
    old=None
    for b in (16.5,40.):
        t=time.time()
        sc,g=matrices(xy,s,b)
        k=2*np.pi*branch(b,s)[0]/mx.c
        g+=4*mx.HERTZ*k**3/(6*np.pi) # leading free-space cross & local
        M=np.asfortranarray(J+sc-.5j*g)
        proj=D.T@(sc-.5j*g)@D
        eigvals,V=eig(M,check_finite=False)
        idx=eigvals.real.argsort()
        z=eigvals[idx]
        V=V[:,idx]
        # At MHz offsets, damping of near-dark close pairs can be below
        # absolute eigensolver accuracy. Recover their widths from v* Gamma v.
        mask=abs(z.imag)<1e-7
        if mask.any():
            A=V[:,mask]
            widths=np.einsum('ij,ij->j',A.conj(),g@A).real/np.sum(abs(A)**2,axis=0)
            assert np.min(widths)>-1e-12
            z[mask]=z[mask].real-.5j*widths
        # Real drives, complex symmetric matrix, unconjugated transpose
        R=(V.T@D)**2/np.einsum('ij,ij->j',V,V)[:,None]
        W=abs(V.conj().T@D)**2
        err=np.max(abs(R.sum(axis=0)-1))
        first=np.max(abs(z@R-np.diag(D.T@M@D)))
        assert err<1e-6 and first<1e-3 and z.imag.max()<1e-12,(err,first,z.imag.max())
        if seed==12345:
            for f in [0+.5j,138.589+.01j]:
                a=np.diag(D.T@solve(f*np.eye(len(z))-M,D,assume_a='gen'))
                residual=np.max(abs((1/(f-z))@R-a))/np.max(abs(a))
                print('direct',f,residual,flush=True)
                assert residual<1e-5
            if b==16.5: old=V
        overlap=abs(np.einsum('ij,ij->j',old.conj(),V)) if old is not None else []
        np.savez(root/f'poles{seed}_{s}_{b:g}.npz',z=z,R=R,W=W,proj=proj,overlap=overlap,err=err,first=first)
        print(seed,s,b,'time',round(time.time()-t,1),'errors',err,first,'peaks',z[W.argmax(axis=0)],flush=True)
if __name__=='__main__':
    for seed in map(int,sys.argv[2:]):run(seed,int(sys.argv[1]))
