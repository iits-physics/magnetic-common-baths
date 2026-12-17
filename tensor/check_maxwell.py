"""Checks for the independent tensor boundary-matching implementation."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from compare_maxwell import (A, ALPHA, EPS, FREQUENCY, GAP, MS, THICKNESS,
                             film_reflections,grid,permeability,response)


def independent_scalar(q,kz,bias):
    mu=permeability(bias,np.array([0.]),"scalar")[0,0,0]
    film_k=np.sqrt(A*A*EPS*mu-q*q)
    sub_k=np.sqrt(A*A*EPS-q*q)
    r01=(mu*kz-film_k)/(mu*kz+film_k)
    r12=(film_k-mu*sub_k)/(film_k+mu*sub_k)
    s=np.exp(2j*film_k*THICKNESS/GAP)
    return (r01+r12*s)/(1+r01*r12*s)


def perpendicular_te(q,kz,bias,sign,substrate_eps=EPS):
    """Analytic Voigt bulk and TE boundary admittances, M along x and k along y."""
    h=bias*.001*28e9/FREQUENCY-1j*ALPHA
    m=MS*28e9/FREQUENCY
    d=1+m*h/(h*h-1)
    g=m/(h*h-1)
    v=(d*d-g*g)/d
    p=np.sqrt(A*A*EPS*v-q*q)
    forward=-(sign*p-1j*g*q/d)/v
    backward=-(-sign*p-1j*g*q/d)/v
    load=-sign*np.sqrt(A*A*substrate_eps-q*q+0j)
    backward_ratio=(forward-load)/(load-backward)*np.exp(2j*p*THICKNESS/GAP)
    input_y=(forward+backward*backward_ratio)/(1+backward_ratio)
    vacuum_y=-sign*kz
    return (vacuum_y-input_y)/(vacuum_y+input_y)


def substrate_peak_check():
    """8 mT lower-wall transverse TE maximum over the Fig. 2 wave-number range."""
    q_grid = np.geomspace(0.02, 30., 800)
    peaks = {}
    for label, substrate_eps in (("conducting_substrate", EPS), ("nonconducting_substrate", 1.)):
        def negative_magnitude(q):
            kz = np.sqrt(A*A - q*q + 0j)
            return -abs(perpendicular_te(q, kz, 8., -1, substrate_eps))

        idx = np.argmin(negative_magnitude(q_grid))
        assert 0 < idx < len(q_grid)-1
        result = minimize_scalar(negative_magnitude, method="bounded",
                                 bounds=(q_grid[idx-1], q_grid[idx+1]),
                                 options={"xatol": 1e-12})
        assert result.success
        peaks[label] = dict(q=result.x, reflection_magnitude=-result.fun)
    assert abs(peaks["conducting_substrate"]["q"] - 0.253) < 0.0005
    assert abs(peaks["nonconducting_substrate"]["q"] - 0.683) < 0.0005
    return peaks


def lossless_surface_pole(bias=8.):
    """Free film, no damping or conductivity, k along y: zero of the TE boundary determinant."""
    h=bias*.001*28e9/FREQUENCY
    m=MS*28e9/FREQUENCY
    d=1+m*h/(h*h-1)
    g=m/(h*h-1)
    v=(d*d-g*g)/d
    def determinant(q):
        p=np.sqrt(A*A*v-q*q+0j)
        kz=np.sqrt(A*A-q*q+0j)
        forward=-(p-1j*g*q/d)/v
        backward=-(-p-1j*g*q/d)/v
        ratio=(forward+kz)/(-kz-backward)*np.exp(2j*p*THICKNESS/GAP)
        return (-kz+(forward+backward*ratio)/(1+ratio)).imag
    numeric=brentq(determinant,.3,.6,xtol=1e-14)
    de=-.5*np.log(((h+m/2)**2-1)/(m*m/4))*GAP/THICKNESS
    return numeric,de


def production_quadrature_check():
    """Compare the figure quadrature with full-circle eigenmode integration."""
    from reproduce_main_figures import response_parallel, tensor_grid

    production = tensor_grid()
    refined = grid(48, 384)
    distances_um = np.array([3., 6., 8.])
    separations = distances_um * 1e-6 / GAP
    biases = [8., 16.5, 19.67, 40.]
    max_error = np.zeros(2)
    for bias in biases:
        coarse_values = np.column_stack(response_parallel(bias, production, distances_um))
        reference = response(bias, refined, separations=separations)
        fine_values = np.array([reference[rho, 'parallel'] for rho in separations])
        max_error = np.maximum(max_error, np.abs(coarse_values - fine_values).max(axis=0))

    def production_decay(bias):
        return response_parallel(bias, production, [6.])[0][0]

    def refined_decay(bias):
        return response(bias, refined, separations=(2.,))[2., 'parallel'][0]

    coarse_zero = brentq(production_decay, 19., 21., xtol=1e-10)
    fine_zero = brentq(refined_decay, 19., 21., xtol=1e-10)
    zero_difference = abs(coarse_zero - fine_zero)
    assert np.all(max_error < 1e-6) and zero_difference < 1e-4, (max_error, zero_difference)
    return dict(production="26 radial nodes per interval, 48 midpoints per quadrant",
                reference="48 radial nodes per interval, 384 azimuths over the full circle",
                biases_mT=biases, parallel_separations_um=distances_um.tolist(),
                max_cross_decay_difference_mHz=max_error[0],
                max_exchange_difference_mHz=max_error[1],
                production_zero_6um_mT=coarse_zero, reference_zero_6um_mT=fine_zero,
                zero_difference_mT=zero_difference)


def main():
    q=np.array([A/3,.005,.3,1,3,5,12,32])
    kz=np.sqrt(A*A-q*q+0j)
    phi=np.array([0.,np.pi/4,np.pi/2,3*np.pi/2])
    scalar_error=voigt_error=normal_mixing=0.
    for b in [3,8,10.55,16.5,40,70]:
        scalar=film_reflections(q,kz,permeability(b,phi,"scalar"))
        matrix=film_reflections(q,kz,permeability(b,phi,"tensor"))
        for j,sign in enumerate([1,-1]):
            scalar_error=max(scalar_error,np.max(abs(scalar[j][...,0,0]-independent_scalar(q,kz,b)[:,None])))
            voigt_error=max(voigt_error,np.max(abs(matrix[j][:,2,0,0]-perpendicular_te(q,kz,b,sign))))
            normal_mixing=max(normal_mixing,np.max(abs(matrix[j][:,2,0,1])))
    biases=[3,8,10.55,16.5,19.85,40,70]
    separations=(1.,2.,8/3)   # rho/L = 3, 6, 8 micrometres
    scan=np.genfromtxt(Path(__file__).resolve().parent/'bias_scan.csv',names=True,delimiter=',')
    rows=[]
    err=scan_err=0.
    for b in biases:
        a=response(b,grid(36,192),separations=separations)
        v=response(b,grid(48,384),separations=separations)
        row=scan[np.argmin(abs(scan['B_mT']-b))]
        for direction in ['parallel','perpendicular']:
            for rho in separations:
                err=max(err,*abs(np.asarray(a[rho,direction])-v[rho,direction]))
            gamma,om=v[1.,direction]
            scan_err=max(scan_err,abs(gamma-row[direction+'_cross_mHz']),abs(om-row[direction+'_exchange_mHz']))
            rows.append(dict(bias_mT=b,direction=direction,cross_decay_mHz=gamma,exchange_mHz=om))
    pole,de_pole=lossless_surface_pole()
    report=dict(max_scalar_TE_reflection_error=scalar_error,max_voigt_TE_reflection_error=voigt_error,
                max_TM_to_TE_at_perpendicular_incidence=normal_mixing,
                lossless_transverse_pole_qL_8mT=pole,damon_eshbach_qL_8mT=de_pole,
                convergence_test="36 nodes/panel x 192 azimuths vs 48 x 384 at 3, 8, 10.55, 16.5, 19.85, 40, 70 mT; rho = 3, 6, 8 um; both directions",
                max_absolute_difference_mHz=err,
                bias_scan_comparison="refined eigenmode values at rho = 3 um vs bias_scan.csv (Cayley-Hamilton propagator), both directions",
                max_bias_scan_difference_mHz=scan_err,refined_results=rows,
                figure_quadrature=production_quadrature_check(),
                lower_wall_transverse_peak_8mT=substrate_peak_check())
    assert scalar_error<1e-8 and voigt_error<1e-8 and normal_mixing<1e-8 and err<1e-6 and scan_err<1e-6 and abs(pole-de_pole)<1e-6, report
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
