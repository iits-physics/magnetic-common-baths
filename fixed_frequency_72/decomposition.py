"""Full-angle wall and polarization decomposition. Run with python3 -B decomposition.py > decomposition.csv."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"referee_checks"))
from returns import responses,cr,SCALE
import numpy as np
import csv
m=np.array([1.,-1j])
lo=1.9e9;hi=cr.branch(16.5,-1)[0]
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['B_mT','f_GHz','sigma_ratio','first_uHz','multi_uHz','yy_uHz','zz_uHz','off_diag_uHz','C_uHz'])
for f in [lo,hi]:
 for x in [lo,hi]:
  for b in [16.5,28.5,40.] + ([55.25355911421343] if (f==hi and x==hi) else []):
   g,h=responses(b,f,7.2,(32,192),sigma=cr.mx.CONDUCTIVITY*x/f)*SCALE*1e3
   p=lambda t:np.vdot(m,t@m).imag
   w.writerow([b,f/1e9,x/f,p(g),p(h-g),h[0,0].imag,h[1,1].imag,h[1,0].real-h[0,1].real,p(h)])
