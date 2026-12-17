"""Compare two limiting exchange boundary conditions for axial NV transitions."""
import csv
import sys
from functools import partial
from circular_response import branch, projected_rates, response_tensor
from exchange_walls import film_walls

def differences(order, nphi):
    for pinning in ("local", "free", "pinned"):
        wall = None if pinning == "local" else partial(film_walls,boundary=pinning)
        for s in (1,-1):
            for distance in (3.,6.):
                rates=[]
                for b in (16.5,40.):
                    frequency,_ = branch(b,s)
                    green=response_tensor(b,frequency,distance,order,nphi,reflection=wall)
                    rates.append(projected_rates(green,s))
                (c1,j1),(c2,j2)=rates
                yield [pinning,s,distance,c1,c2,j1,j2,2*(c2-c1),2*(j2-j1)]

if __name__=="__main__":
    writer=csv.writer(sys.stdout)
    writer.writerow(["boundary","ms","rho_um","cross1_mHz","cross2_mHz","exchange1_mHz","exchange2_mHz","delta_linewidth_Hz_N1000","delta_frequency_Hz_N1000"])
    writer.writerows(differences(int(sys.argv[1]),int(sys.argv[2])))
