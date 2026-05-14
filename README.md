# H-Diffusion Microkinetics Pipeline for Mo–S Nanoclusters

A Python pipeline for computing hydrogen surface-diffusion rates on Mo–S nanoclusters
using a NEP machine-learning interatomic potential, and comparing them to HER
turnover rates from a coupled microkinetic model.

**Scientific question:** Does H diffuse on the cluster surface faster or slower
than the HER reaction proceeds at one site? If ⟨k_hop⟩ ≫ k_HER, the localized-
intermediates assumption in single-site Volmer–Heyrovsky models is valid.
If not, multi-site Tafel recombination on adjacent sulfide pairs becomes viable.

**Result for Mo₆S₈ (Phase 1):** ⟨k_hop⟩/k_HER ≈ 10⁶ at 300 K → H diffuses
one million times faster than HER proceeds → localized-intermediates assumption
is validated.

---

## Installation

**Recommended — with `uv` (single command, creates `.venv` automatically):**

```bash
# Install uv once (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh   # Linux/macOS/HPC
# or on Windows:
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Clone + install
git clone https://github.com/Mirzam2/h-diffusion-microkinetics.git
cd h-diffusion-microkinetics
uv sync                  # creates .venv and installs all dependencies
uv run python smoke_test.py   # verify
```

**Classic pip + venv:**

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS/HPC
# or: .venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

| Package | Role |
|---------|------|
| `ase` | Atoms, NEB, BFGS relaxation |
| `scipy` | Hessian + least-squares steady-state solver |
| `calorine` | CPUNEP — ASE-compatible NEP calculator |
| `plotly` | Self-contained interactive HTML dashboard |
| `matplotlib` | Per-site kinetics PNG output |

> **HPC note:** `plotly` embeds JS inline — dashboard works without internet.
> For GPU NEP set `nep.device: cuda` in `config.yaml` (V100 only worthwhile for >50 atoms).
> `uv` works on HPC login nodes without root — no conda/module needed.

---

## Quick Start — Mo₆S₈ Template

A pre-relaxed Mo₆S₈ cluster geometry is included in `data/Mo6S8.xyz`.

**1. Set your NEP potential path** in `config.yaml`:
```yaml
nep:
  potential_file: /path/to/nep.txt   # your trained NEP v4 model
  device: cpu                         # or "cuda"

geometry:
  cluster_file: data/Mo6S8.xyz
```

**2. Run the full pipeline:**
```bash
bash run_all.sh
```

This runs all 10 steps and writes `results/report/dashboard.html`.

**3. Open the dashboard:**
```bash
# locally
open results/report/dashboard.html

# on HPC — copy to laptop first
scp user@hpc:results/report/dashboard.html .
```

**4. Per-site kinetics PNGs** (optional, separate script):
```bash
python 09_plot_site_kinetics.py
# → results/microkinetics/site_kinetics_{A,B,C,...}.png
```

---

## Pipeline Steps

| Step | Script | Output |
|------|--------|--------|
| 01 | `01_find_minima.py` | H adsorption minima, deduplicated |
| 1.5 | `015_classify_sites.py` | Symmetry orbit types (A, B, C, …) |
| 02 | `02_build_graph.py` | Type-resolved transition graph |
| 03 | `03_run_neb.py` | NEB paths (IDPP → CI-NEB) |
| 3.5 | `035_decompose_paths.py` | Decompose composite paths into elementary hops |
| 3.7 | `037_neb_elementary.py` | Re-run NEB on each elementary segment |
| 04 | `04_vibrations.py` | Hessians + Vineyard prefactors + TST rates |
| 05 | `05_summarize.py` | Boltzmann-averaged ⟨k_hop⟩, k_hop/k_HER table |
| 06 | `06_visualize.py` | Interactive Plotly dashboard |
| 07 | `07_validate_paths.py` | *(optional)* Structural path validation |
| 08 | `08_microkinetics.py` | Coupled diffusion + HER microkinetics (J–U sweep) |
| 09 | `09_plot_site_kinetics.py` | Per-site coverage + rate PNGs |

Each step caches its output to `results/<step>/`. Delete a subdirectory to force a redo.

---

## Key Output Files

```
results/report/
  dashboard.html          # self-contained interactive dashboard (~5 MB)
  final_summary.json      # ⟨k_hop⟩ per T, k_hop/k_HER ratio, type breakdown
  final_table.csv         # machine-readable Arrhenius table

results/microkinetics/
  j_vs_U.csv              # J_total, J_V, J_H, J_T, J_des vs potential
  coverages.csv           # θ_H, θ_H2 per type vs potential
  summary.json            # Tafel metrics: j₀, η₁₀, Tafel slope
  site_kinetics_A.png     # per-site kinetics (run step 09)
  site_kinetics_B.png
  ...
```

---

## Dashboard Contents (06_visualize.py)

The HTML dashboard contains 8 interactive figures:

| # | Figure | What it shows |
|---|--------|---------------|
| 1 | Arrhenius | log k_fwd vs 1000/T per transition + ⟨k_hop⟩ |
| 2 | Energy landscape | ΔE bands + Boltzmann populations (T slider) |
| 3 | Transition graph | Circular graph, edge width ∝ log(k), color = Eₐ (T slider) |
| 4 | 3D site map | H adsorption sites colored by type on Mo+S backbone |
| 5 | 3D site map (alternative view) | — |
| 6 | Polarization curve | J vs U, component breakdown (J_V, J_H, J_T) |
| 7 | Volcano plot | η₁₀ vs ΔG_H, ΔG_H₂, 2D heatmap, ΔG_H−ΔG_H₂ |
| 8 | Free energy diagram | HER reaction coordinate for all types at U = −η₁₀ |

Toggle ☀/☾ in the top-right corner to switch between dark and light themes.

---

## Adapting to Other Clusters

The pipeline is cluster-agnostic. To run on Mo₃S₁₃ or any other system:

1. Point `geometry.cluster_file` at your pre-relaxed bare cluster XYZ.
2. Adjust `config.yaml` tolerances if needed:
   - Mo₃S₁₃ has many close S–S pairs → decrease `dedup_rmsd_tol` to ~0.05 Å
   - Larger clusters → increase `graph.pair_cutoff` if needed
3. Provide a new `nep.potential_file`.
4. Set `analysis.k_HER_reference_invs` from your microkinetic model.

---

## Mo₆S₈ Reference Results (Phase 1)

| T (K) | ⟨k_hop⟩ (s⁻¹) | k_hop / k_HER |
|--------|---------------|---------------|
| 300 | 6.75 × 10⁹ | 1.69 × 10⁶ |
| 350 | 3.56 × 10¹⁰ | 8.91 × 10⁶ |
| 400 | 1.24 × 10¹¹ | 3.10 × 10⁷ |
| 500 | 7.10 × 10¹¹ | 1.78 × 10⁸ |
| 700 | 5.12 × 10¹² | 1.28 × 10⁹ |

k_HER reference: j₀ ≈ 1.3·10⁻¹ mA/cm², ρ_sites = 10¹⁴ cm⁻² → k_HER ≈ 4·10³ s⁻¹.

---

## Citation

If you use this pipeline, please cite:

> Bychkov, Kravtsov, Kruglov, *Nanoscale* **17**, 27233 (2025).

---

## Smoke Test (no NEP required)

```bash
python smoke_test.py
```

Uses ASE EMT on a small Cu+H cluster. Exercises every code path in < 1 minute.
Numbers are nonsense — only use to verify the pipeline runs after code changes.
