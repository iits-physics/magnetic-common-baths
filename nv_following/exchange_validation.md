# Boundary-condition sensitivity of the NV comparison

The experiment modeled here has two aligned NV axes, the positive film magnetization and separation along x, two identical 200 nm films and a 3 µm vacuum gap. Each branch is selected separately. The transition frequency and circular matrix element follow the axial spin-1 Hamiltonian with zero strain. The damping, conductivity and saturation magnetization are the manuscript values.

The optional exchange solver solves Maxwell's equations and the linearized Gilbert equation simultaneously. With time dependence exp(−iωt), the two magnetic equations in the film are

    H_eff m_y + i m_z = (ω_M/ω) H_y
    H_eff m_z − i m_y = (ω_M/ω) H_z
    H_eff = γ B/ω − iα + (2γ A_ex/M_s ω)(k_parallel² − ∂²/∂z²).

Here γ is in angular-frequency units. The local static magnetization is uniform. The eight film modes include the two transverse magnetization components and their derivatives. Tangential electric and magnetic fields match at the two interfaces of each film. Both interfaces of each film are either free (normal derivatives of transverse magnetization zero) or fully pinned (transverse magnetization zero). The substrate retains its conductivity. These are alternative ideal surface models. Intermediate pinning, asymmetric surface anisotropies and exchange across an interface require sample-specific inputs. The exchange stiffness is 8.2 pJ/m, the room-temperature cold-worked Ni example in the manuscript.

Run from this directory with the manuscript's NumPy and SciPy environment:

    python3 compare_pinning.py 36 160 > pinning_fine.csv

The columns cross1, cross2, exchange1 and exchange2 are scattering corrections in mHz per pair at 16.5 and 40 mT. The last two columns give differences in Hz for two equal uniform modes of 1000 participating spins in the weak-excitation, negligible-thermal-occupation limit. Each difference equals twice the difference between its pair columns after converting units and applying the ensemble factor. The corresponding frequency-dependent vacuum terms are available from circular_response.free_green. The file pinning_refined.csv uses 26 radial nodes per interval and 96 azimuths, and pinning_coarse.csv uses 14 and 32. For a wall-level local-limit check, decreasing A_ex by successive factors of 100 brought the reflection amplitudes toward the local Polder result for both boundary conditions at sample wave numbers 0.3, 1 and 3. This checks the local limit and grid stability. For the fixed-frequency zz response at 6 µm, the separate propagation algorithm in ../referee_checks/boundary_subspace.py checks the free and pinned zeros against this eigenmode solution. This comparison uses the same physical assumptions. The circular NV values are sensitivity estimates for ideal boundaries.
