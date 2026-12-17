# Circular NV projection in the local Polder cavity

This calculation uses identical electronic NV transitions at the cavity midplane. Both NV axes, the separation vector, both film magnetizations and the uniform uncompensated field point along the laboratory x axis. For a field B, the electronic Hamiltonian in frequency units is D Sx² + (g μB/h) B Sx, with D = 2.87 GHz and g = 2.00231930436256. The branch s = +1 or −1 has frequency D + s(g μB/h) B and emission moment proportional to y + i s z. The moment of each Cartesian component has magnitude g μB/√2. These ideal axial branches assume negligible strain, hyperfine mixing and static gradients.

For each frequency the vacuum wave number, film permeability, conducting permittivity, propagating sector, evanescent sector and both reflection matrices are recomputed. The tangential wave amplitudes in each direction are TE electric E_v/a and TM electric E_u/a, where a=k₀L. A magnetic dipole emits an electric wave proportional to −k × m. In dimensionless wave numbers its TE amplitude is q m_z − k_z m_u and its TM amplitude is k_z m_v. After the reflected waves return to the midplane, H_u = −k_z E_v/a, H_v = a²(E_u/a)/k_z and H_z = q E_v/a in impedance-scaled units. The solver combines both polarizations and all cavity round trips. This gives a laboratory yy, yz, zy, zz scattering response in inverse cubic metres with independent source and observation indices.

Identical parallel films and two midplane probes give spatial inversion symmetry, G_AB = G_BA. The causal exchange coefficient including the two virtual paths is obtained by contracting the generalized Hermitian part of the retarded magnetic Green tensor, and emission by contracting its generalized anti-Hermitian part divided by i. For the shared circular moment these reduce to the real and imaginary parts of K_s = G_yy + G_zz + i s (G_yz − G_zy). The exchange sign follows H_exchange = ħ Ω₁₂ σ₁⁺σ₂⁻ + h.c. The CSV values are scattering corrections divided by 2π, in millihertz. Free-space exchange is also listed at each measured frequency. Ensemble predictions assuming N participating spins per mode and equal pair couplings scale the cross-decay and exchange by N; measured linewidth and signed frequency differences carry the additional factor two.

From this directory, run the following commands with NumPy and SciPy installed.

```sh
python3 circular_response.py --output tensor_endpoints.csv
python3 circular_response.py --distance-um 6 --range 16.5 40 .25 --order 24 --nphi 96 --output tensor_6um_scan.csv
python3 validate_circular.py
```

The endpoint calculation uses 36 nodes on each radial panel and 192 directions on a full azimuthal circle. The 6 µm scan samples 95 biases per branch. The verification compares isotropic TE/TM wall matching against a separate scalar Fresnel/Bessel integral with adaptive radial quadrature. It also checks inversion, generalized Hermitian projection, free-space normalization, and convergence to a finer tensor quadrature. The background film is local: exchange stiffness and surface pinning require a different reflection callback.
