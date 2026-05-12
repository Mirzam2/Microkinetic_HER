# Phase 1 — Open Ideas & Future Tasks

## Validation (priority — before trusting final numbers)
- [ ] Run `07_validate_paths.py` — backbone RMSD check on all 13 accepted transitions
      Flag any path where Mo+S backbone moves > 0.3 Å at saddle (cluster distortion, not H diffusion)
- [ ] DFT spot-check on 3 key saddles: B→B (9.5 meV), A→B (301 meV), A→C (635 meV)
      Compare NEP vs DFT barrier height; > 100 meV discrepancy → active-learning round needed
- [ ] MD spot-check: short GPUMD NVT at 300 K, count actual B→B hops
      Ratio k_MD/k_TST ≈ 1 validates TST; large deviation → recrossing / anharmonicity
- [ ] Physically label types A, B, C, D (which Mo/S coordination site each type represents)
      Open results/orbits/representatives/site_type_0X.xyz in OVITO, measure H–Mo/S distances
- Распараллелить подсчет NEB используя несколько CPU, через multiprocessing или pool

Мои идеи:
- Распараллелить подсчет NEB используя несколько CPU, через multiprocessing или pool
-Добавить что бы из новых структур искал максимально разные
-Починить проблему с перезапуском

## Dashboard / Visualization
- [X] Figure 4 in 06_visualize.py: 3D spatial scatter of all H sites per type on cluster backbone
      (implemented — see fig_sites_3d())
- [ ] Export per-type multi-frame XYZ for OVITO (all orbit members in one file per type)
- [ ] Add Ea vs |ω_imag| scatter plot as diagnostic figure in dashboard

## Robustness
- [ ] Sensitivity analysis: rerun with energy_tol_eV = 0.0025 and 0.010, compare n_types
- [ ] Test pipeline on a different cluster (Mo6S12 or Mo3S13) to check generality
- [ ] RMSD-based orbit detection for low-symmetry clusters
      (current energy-binning loses orbit-reduction benefit when no symmetry)

## Phase 2 (implement only if k_hop/k_HER < 10 — currently ~1.7e6 at 300 K, Phase 2 not needed)
- [ ] Anharmonic ΔF‡(T): constrained MD or umbrella sampling along NEB path (GPUMD + PLUMED)
- [ ] Bennett–Chandler κ: short trajectories from saddle, count recrossings
- [ ] Wigner quantum correction multiplier for T < 400 K
      T_c ≈ hω_imag/(2πk_B); for ω_imag ~ 400 cm⁻¹ → T_c ≈ 300 K, borderline

## Known issues / rejected paths
- path_A_C_c1_seg1: NOT_CONVERGED_CI, SADDLE_ZERO_MODES=7 (nu0=null)
- path_B_B_c3_seg1: NOT_CONVERGED_CI, SADDLE_ZERO_MODES=8 (nu0=null)
- path_B_C_c2_seg0: NOT_CONVERGED_CI, SADDLE_HAS_0_IMAG (nu0=null)
- path_B_C_c3_seg1: NOT_CONVERGED_CI, SADDLE_ZERO_MODES=9, SADDLE_HAS_0_IMAG (nu0=null)
- path_C_D_c0_seg0: SADDLE_HAS_2_IMAG (nu0=null)
