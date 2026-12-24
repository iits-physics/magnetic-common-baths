"""Phase-selective linear absorption and exact complex-pole readout; frequencies in Hz."""
import numpy as np,csv
from geometry import root,make
from kernel import matrices
from scipy.optimize import brentq
from scipy.spatial.distance import pdist
def data(seed,s,b):
    with np.load(root/f'poles{seed}_{s}_{b:g}.npz') as d:return dict(d)
def spec(d,f,L=0):
    x=np.atleast_1d(f)
    return np.vstack([-((1/(t[:,None]+.5j*L-d['z']))@d['R']).imag/np.pi for t in np.array_split(x,(len(x)+255)//256)])
def peak(d,anchor,L,sign,scale):
    # Closest local peak in a narrow window or global maximum of smoothed envelope
    def val(x):return -((1/(x+.5j*L-d['z']))@d['R'][:,sign]).imag/np.pi
    xs=anchor+scale*np.linspace(-1,1,601)
    v=spec(d,xs,L)[:,sign]
    i=np.argmax(v)
    assert 0<i<len(xs)-1
    def derivative(x):return ((1/(x+.5j*L-d['z'])**2)@d['R'][:,sign]).imag/np.pi
    p=brentq(derivative,xs[i-1],xs[i+1],xtol=1e-12)
    def side(a):
        prev=p
        for dx in np.geomspace(scale/10000,scale*40,900):
            x=p+a*dx
            if val(x)<val(p)/2:return brentq(lambda t:val(t)-val(p)/2,prev,x)
            prev=x
        raise ValueError('no FWHM')
    return np.array([side(1)-side(-1),p,val(p)])
def check_moments(seed,s,xy,J,ds):
    """Compare symmetric first moments with the interdisk block in Hz."""
    n=len(xy)//2
    values=[]
    for b,d in zip((16.5,40.),ds):
        sc,_=matrices(xy,s,b)
        projected=2*(J[:n,n:]+sc[:n,n:]).sum()/n
        z,R=d['z'],d['R']
        np.testing.assert_allclose(R.sum(axis=0),1,rtol=0,atol=1e-7)
        # A common width w translates all poles by -iw/2. Unit areas cancel it.
        for w in (0.,1e4):
            moment=((z-.5j*w)@(R[:,0]-R[:,1])).real
            np.testing.assert_allclose(moment,projected,rtol=0,atol=1e-5)
        values.append(moment)
        print(f'D1 {seed} {s:+d} {b:g} mT {moment:.10g} Hz error {abs(moment-projected):.4g}')
    return values[1]-values[0]


def metrics(seed,s):
    ds=[data(seed,s,b) for b in (16.5,40.)]
    i=ds[0]['W'].sum(axis=1).argmax()
    d,e=ds
    z=d['z'][i]; idx=np.argmin(abs(e['z']-z))
    proj=np.diff([np.diag(a['proj'])[0]-np.diag(a['proj'])[1] for a in ds])[0]
    xy,J,_=make(seed)
    delta=check_moments(seed,s,xy,J,ds)
    np.testing.assert_allclose(delta,proj.real,rtol=0,atol=2e-5)
    dz=e['z'][idx]-z
    row=dict(seed=seed,branch=s,min_nm=pdist(xy).min()*1000,project_dW=-2*proj.imag,project_df=proj.real,
        max_pct=100*d['W'].max(),same_max=int(all(a['W'][:,0].argmax()==a['W'][:,1].argmax() for a in ds)),
        eff_plus=1/np.sum((d['W'][:,0]/d['W'][:,0].sum())**2),eff_minus=1/np.sum((d['W'][:,1]/d['W'][:,1].sum())**2),
        pole_f=z.real, pole_W=-2*z.imag,near_dW=-2*dz.imag,near_df=dz.real,nearest_same_rank=int(idx==i))
    for L in (100,1000,10000,100000):
        ab=np.array([[peak(a,0,L,j,max(L,600)) for j in range(2)] for a in ds])
        change=(ab[1,0]-ab[1,1])-(ab[0,0]-ab[0,1])
        row.update({f'W{L}':ab[:,:,0].mean(),f'dW{L}':change[0],f'df{L}':change[1]})
    if seed==12345:
        for L in (0,):
            ab=np.array([[peak(a,a['z'][i].real,L,j,(-2*a['z'][i].imag if not L else 1.)) for j in range(2)] for a in ds])
            np.savetxt(root/f'local{s}.csv',ab.reshape(4,3),delimiter=',',header='width_Hz,peak_Hz,height_per_Hz (16.5 plus/minus then 40 plus/minus)')
    return row
if __name__=='__main__':
    rows=[]
    for seed in range(12345,12355):
        for s in (1,-1):
            rows.append(metrics(seed,s))
    # Preserve the published values for an independent, repeatable comparison.
    with (root/'results.csv').open() as f:
        expected={(int(r['seed']),int(r['branch'])):r for r in csv.DictReader(f)}
    assert len(expected)==len(rows)
    for r in rows:
        ref=expected[r['seed'],r['branch']]
        for key in r:
            if key.startswith(('project_', 'W', 'dW', 'df')):
                np.testing.assert_allclose(r[key],float(ref[key]),rtol=0,atol=1e-5,
                                           err_msg=f"{r['seed']} {r['branch']} {key}")
    with (root/'results_recomputed.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for s in (1,-1):
        sample=[r for r in rows if r['branch']==s]
        med={k:np.median([r[k] for r in sample]) for k in ('W10000','dW10000','df10000')}
        print(f"branch {s:+d}, 10 kHz median W, dW, df (Hz):",*med.values())
        print('0.1 kHz increases in FWHM difference:',sum(r['dW100']>0 for r in sample))
    print('All first moments and projected and peak-based observables passed.')
