"""Diagnostic controls only. Hold sigma*f fixed for film and substrate.
At fixed f, evaluate the actual Polder tensor, varying conductivity only.
Residual vacuum retardation varies with f."""
import numpy as np
from sweep import initial, cr, scale, write
def controls():
 rows=[]
 for b in (16.5,28.5,40.,55.25356):
  for f in (1.9,initial):
   for sf in (1.9,initial):
    sigma=cr.mx.CONDUCTIVITY*sf/f
    _,mu,match,a=cr.local_solver(f*1e9,sigma)
    def reflect(q,kz,phi,bias,freq):return match(q,kz,mu(bias,phi,'tensor'))
    t=cr.response_tensor(b,f*1e9,7.2,26,160,reflection=reflect)
    y,z,odd=scale*np.array([t[0,0],t[1,1],-1j*(t[0,1]-t[1,0])]).imag
    row=[b,f,sf/f,sf,y,z,odd,y+z+odd]
    print(*row,flush=True);rows.append(row)
 write('screening','mT GHz relative_conductivity sigma_f_normalized yy_uHz zz_uHz cross_terms_uHz full_uHz',rows)
if __name__=='__main__':controls()
