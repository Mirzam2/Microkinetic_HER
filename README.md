# Phase 1: H-diffusion barriers on Mo–S nanoclusters

Harmonic-TST pipeline for computing H surface-diffusion rates with a NEP
potential, designed to compare against HER turnover from your microkinetic
model (`k_HER` from the ACS Energy Materials benchmark, ~10³–10⁴ s⁻¹ at
operating overpotential for Mo₆S₈).

## What it does

1. **`01_find_minima.py`** — relaxes the bare cluster, then a grid of H-on-cluster
   start positions, deduplicates by energy + Kabsch-aligned H position →
   inequivalent minima.
2. **`02_build_graph.py`** — collects pairs of minima within a distance cutoff.
3. **`03_run_neb.py`** — IDPP-initialised NEB → climbing image NEB for every
   pair, with `remove_rotation_and_translation=True` (essential for floating
   clusters).
4. **`04_vibrations.py`** — finite-difference Hessian at each minimum and saddle,
   classifies modes (imag/zero/real), Vineyard prefactor `ν₀`, classical TST
   rate `k = ν₀ exp(-Eₐ/kT)`.
5. **`05_summarize.py`** — Boltzmann-averaged hop rate ⟨k⟩(T), Arrhenius plot,
   site graph, comparison with `k_HER`.

## Caching

Each stage writes to `results/<stage>/` and skips work that's already
done. Delete the relevant subdirectory to force a redo. Hessians are
particularly expensive — they're cached as `.npz`.

## Setup

```bash
pip install ase numpy pyyaml matplotlib calorine
```

`calorine` provides `CPUNEP` — the ASE-compatible Python wrapper for NEP
v4 potentials (https://gitlab.com/materials-modeling/calorine).
For tiny systems (< 50 atoms) CPU mode beats GPU due to launch overhead.

## Configure

Edit `config.yaml`:
- `nep.potential_file`: path to your trained `nep.txt`
- `geometry.cluster_file`: pre-relaxed bare cluster (xyz/vasp/cif)
- `analysis.k_HER_reference_invs`: HER turnover rate from your microkinetic
  model — for Mo₆S₈ at η=η₁₀, derived from `j₀ = 1.3·10⁻¹ mA/cm²` and
  `ρ_sites = 10¹⁴ cm⁻²` gives ~4·10³ s⁻¹.

## Run

```bash
bash run_all.sh
```

…or run any stage individually for debugging.

## Output (the part that goes in your paper)

`results/report/final_summary.json` — for each temperature, the
Boltzmann-averaged ⟨k_hop⟩, the ratio to `k_HER`, and per-site populations.

The verdict you're looking for:

* `⟨k_hop⟩ ≪ k_HER` at operating T → "Localized intermediates"
  assumption (your section 2.2.6) is **validated**, single-site model OK.
* `⟨k_hop⟩ ≳ k_HER` → diffusion is fast enough to mediate Tafel
  recombination on paired sulfide motifs (relevant for Mo₃S₁₃).

## Sanity checks built in

- Bare cluster relaxation must converge.
- Minima dedup logs multiplicities (high multiplicity → many starts collapsed
  into one symmetric site, expected).
- NEB flags: NOT_CONVERGED_CI, SADDLE_AT_ENDPOINT, INTERIOR_MIN_AT_*,
  NEGATIVE_BARRIER.
- Vibrations flag minima with imag modes (not a true minimum) and saddles
  with ≠1 imag mode (not first-order saddle).

## Recommended pre-flight check (before trusting numbers)

Pick one converged NEB path, take its 7 images, recompute single-point DFT
(your usual functional) on each, and compare profile vs NEP.
- Δ(barrier height) < 0.05 eV → fine
- 0.05–0.10 eV → borderline, decide based on your tolerance
- > 0.10 eV → active-learning round needed: add saddle-region configs to
  training set, refit NEP, rerun.

## Re-using for other clusters

The whole pipeline is cluster-agnostic. To run on Mo₃S₁₃ or anything else,
just point `geometry.cluster_file` at a different XYZ. The grid generation
in `01_find_minima.py` uses heuristics based on chemical symbols (S vs Mo)
and adapts automatically.

For Mo₃S₁₃ specifically, you'll likely want to **decrease `dedup_rmsd_tol`
to ~0.05 Å** and **increase `bridge_cutoff` to 4.5 Å** — that cluster has
many close S-S pairs in disulfide motifs that would otherwise be falsely
merged.
