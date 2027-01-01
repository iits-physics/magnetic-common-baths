import numpy as np
from sweep import initial, kernels, write
rows=[]
for f in (1.9,initial):
 for b in np.arange(16.5,60.1,.5):
    a,v=kernels(f,f,16,112)(b)
    rows.append([f,b,a,v,a-v])
write('extension','GHz mT full_uHz first_uHz multi_uHz',rows)
