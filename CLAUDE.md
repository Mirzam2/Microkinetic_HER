# CLAUDE.md — H-diffusion barriers on Mo–S nanoclusters via NEP

This file is a project handoff guide for Claude Code.
**Read it fully before making any changes.** The pipeline has nine ordered
stages with subtle interactions between them; piecemeal edits without
understanding the whole have caused regressions in the past.

---

## 1. What this project does

We compute hydrogen surface-diffusion rates on Mo–S nanoclusters
(primarily Mo₆S₈) using a NEP machine-learning interatomic potential
fitted from DFT, and compare them to HER turnover rates from a separately
developed microkinetic model.

**The scientific question:** does H diffuse on the cluster surface faster
or slower than the HER reaction proceeds at one site? If much faster,
multi-site mechanisms (Tafel recombination on adjacent sulfide pairs)
become viable and the existing single-site Volmer–Heyrovsky microkinetic
model (Bychkov et al., Nanoscale 2025; the paper this project supports)
must be extended.

**Reference HER rate:** for Mo₆S₈ at η = η₁₀ ≈ 217 mV, the microkinetic
model gives j₀ ≈ 1.3·10⁻¹ mA/cm². With ρ_sites ≈ 10¹⁴ cm⁻², that's
k_HER ≈ 4·10³ s⁻¹ per site. This is the number the diffusion rate is
benchmarked against.

**Method:** harmonic transition-state theory (hTST) with full Vineyard
prefactors. Quantum effects (tunnelling, ZPE corrections) are deliberately
excluded for this phase — the ratio k_hop/k_HER mostly cancels them.

---

## 2. The user

Григорий ("Гриша") Бычков. PhD-level computational chemist working on
HER electrocatalysts. Conducts MD on an HPC cluster:

- login node `an01`
- HPC username `georgii.bychkov`
- single Tesla V100-SXM2-16GB
- GPUMD 5.1, NEP v4 potential

NEP details:
- Foundation model: 89-element universal `nep89_20250409.txt`
- Fine-tuned on ~27,500 configurations to a 3-type (Mo, S, H) model
- Architecture: `version 4`, `zbl 2`, `cutoff 6 5`, `n_max 4 4`,
  `basis_size 8 8`, `l_max 4 2 1`, `neuron 80`
- Energy RMSE ~20 meV/atom (acceptable for diffusion path work; force
  RMSE matters more here than energy RMSE)
- Known GPUMD bug: `fine_tune` cannot be combined with `restart 1` (this
  is a workflow constraint Гриша already filed against the GPUMD repo;
  not relevant to this Phase 1 pipeline since we don't retrain here)

The user prefers Russian for discussion. Code, comments, commit messages,
and file names should remain in English. He thinks like a physicist —
favours physical sanity checks over ML intuition, will push back if a
numerical result violates a known bound (like the kT/h ceiling on TST
rates), wants every formula stated explicitly with reasoning.

He has read every line of code so far and validates results against
intuition before trusting them. Don't paper over warnings or surprising
numbers — flag them.

---

## 3. Project structure

```
phase1_diffusion/
├── config.yaml                  # all tunable parameters
├── nep_calculator.py            # calorine wrapper (CPUNEP / GPUNEP)
├── 01_find_minima.py            # H grid → relax → dedup
├── 015_classify_sites.py        # group minima into symmetry orbits (= types)
├── 02_build_graph.py            # type-resolved transition graph
├── 03_run_neb.py                # NEB on type-representative pairs
├── 035_decompose_paths.py       # split composite paths into elementary segments
├── 037_neb_elementary.py        # clean NEB on each elementary segment
├── 04_vibrations.py             # Hessian + Vineyard prefactor + rates
├── 05_summarize.py              # type-resolved kMC + comparison with k_HER
├── 06_visualize.py              # generate interactive Plotly dashboard (step 9/9)
├── run_all.sh                   # master driver: 9 steps, 01 → 06
├── smoke_test.py                # EMT-based end-to-end test (no NEP needed)
├── CLAUDE.md                    # this file
├── utils/
│   ├── alignment.py             # Kabsch alignment of cluster backbone
│   ├── deduplicate.py           # energy + RMSD merging of minima
│   ├── io_helpers.py            # YAML config + JSON dump/load + logging
│   └── plotting.py              # matplotlib helpers for static NEB profile plots
└── results/                     # all caches; safe to rm to redo
    ├── minima/                  # step 01 output
    ├── orbits/                  # step 015 output
    ├── graph/                   # step 02 output
    ├── neb/                     # step 03 output (raw NEB on type pairs)
    ├── elementary/              # step 035 output (decomposed segments + all_types.json)
    ├── elementary_neb/          # step 037 output (clean NEBs)
    ├── vibs/                    # step 04 output (Hessians + rates, summary.json)
    └── report/                  # step 05+06 output
        ├── final_table.csv      # ⟨k_hop⟩ vs T table
        ├── final_summary.json   # full results with type breakdown
        ├── transition_matrix.csv
        └── dashboard.html       # step 06 — self-contained Plotly dashboard (~5 MB)
```

Files prefixed with a number import each other dynamically via
`importlib.util.spec_from_file_location` because Python doesn't allow
import of files starting with digits. See `037_neb_elementary.py` for
the pattern; reuse it if adding new steps.

---

## 4. The pipeline, step by step

Each step writes to its own subdirectory and skips work that's already
done. To redo one step, delete its subdirectory only — downstream steps
will rerun. To redo everything, delete `results/`.

### Step 1 — `01_find_minima.py`

1. Loads bare cluster from `geometry.cluster_file`, centres in vacuum box,
   relaxes with FixCom (no drift). Writes `results/minima/reference_bare.xyz`.
2. Generates H starting positions: above each backbone atom (per-element
   distance from `minima_search.h_above_atom`) and above midpoints of
   atom pairs within `minima_search.bridge_cutoff`.
3. Builds cluster+H, relaxes each with BFGS, FixCom.
4. Filters non-binding configs (energies > E_min + `binding_filter_eV`).
5. Deduplicates by (energy bin, Kabsch-aligned H position RMSD). Tolerances
   are intentionally loose (`dedup_E_tol: 0.020`, `dedup_rmsd_tol: 0.40`)
   to handle NEP-cluster anharmonicity ("Mo₆ breathing").
6. Writes `site_NN.xyz` and `summary.json` per inequivalent minimum.

For Mo₆S₈ expects ~60 minima after dedup — these are NOT all distinct
physical sites, they're orbit members under the cluster's point group.
Symmetry collapse happens in step 1.5.

### Step 1.5 — `015_classify_sites.py`

Groups minima with identical NEP energies (within `orbits.energy_tol_eV`,
default 5 meV) into symmetry orbits. Each orbit is a "type":
- one representative geometry
- multiplicity = orbit size (number of physically equivalent sites)
- type label A, B, C, ...

Also filters endohedral / artefact sites: any minimum with H closer to
the cluster centre than `orbits.min_distance_from_centre` (default 2.5 Å)
is dropped. This catches numerical artefacts like H positions inside the
Mo₆ octahedron.

For Mo₆S₈ expects ~9 types. Verify by checking energy gaps in
`results/orbits/types.json` — should see clear plateaus at 0, ~0.21,
~0.24, ~0.38 eV etc., not a continuum.

### Step 2 — `02_build_graph.py`

For each pair of types (α, β):
- finds all type-β members within `graph.pair_cutoff` of the type-α
  representative
- buckets them by H-H distance (`graph.distance_bucket_AA`, default 0.5 Å)
  to separate cis vs trans neighbours into distinct "transition classes"
- picks one representative target per bucket
- records multiplicity m_{αβc} = number of equivalent neighbours per α-site
  in this transition class

For α == β (intra-type hops, like apical→apical between adjacent vertices
of the Mo₆ octahedron), the closest non-self orbit member is used. These
are physically the most important transitions because they enable
long-range surface migration of H.

Output: `results/graph/transitions.json` — typically 10-20 entries for
Mo₆S₈ instead of the 974 raw site pairs from the un-symmetrised graph.

### Step 3 — `03_run_neb.py`

Two-stage NEB on each type-representative pair:
- linear interpolation → IDPP refinement → regular NEB to fmax_pre_ci
  (default 0.10 eV/Å) → climbing-image NEB to fmax_final (default 0.03 eV/Å)
- `remove_rotation_and_translation=True` (essential for floating clusters)
- spring constant passed as np.full(n_images-1, k_spring) — passing a
  scalar breaks ASE 3.23+ (silent corruption of `neb.k`)

Sanity flags emitted: NOT_CONVERGED_CI, SADDLE_AT_ENDPOINT,
INTERIOR_MIN_AT_*, NEGATIVE_BARRIER. INTERIOR_MIN_AT_* signals composite
paths; these get post-processed in step 3.5.

### Step 3.5 — `035_decompose_paths.py` (the trickiest step, read carefully)

Many NEB paths between two minima go through one or more *intermediate*
minima. For example, a path from one Mo₃-face site (B) to another Mo₃-face
site (B) often dips through an apical site (A) — physically B→A→B, not
a single B→B hop. Treating it as one B→B transition with the maximum
profile point as the "saddle" is wrong: the rate gets reported as
exp(-ε/kT) where ε is some small barrier between B and the much lower A,
inflating k_hop by orders of magnitude.

Algorithm:
1. Read each NEB profile from step 3.
2. `find_interior_minima(profile, e_tol=0.005)` returns indices of images
   that are local minima of the energy profile (using `e_tol` to avoid
   splitting on FD noise).
3. Split the path at each interior minimum into segments.
4. For each segment, **re-relax both endpoints** with BFGS (FixCom). The
   intermediate images from NEB are not yet at true minima.
5. Classify each relaxed endpoint by site type:
   - First, energy + H-position match against existing types
   - Energy-only match against orbit members (positions differ by symmetry,
     but energy is the type fingerprint)
   - Otherwise, register as a newly-discovered type X1, X2, ...

Output: `results/elementary/segments.json` lists every elementary
(min → saddle → min) hop, plus `all_types.json` with original + discovered
types merged.

### Step 3.7 — `037_neb_elementary.py`

For each elementary segment from step 3.5:
- If it came from a non-composite path: just copy the existing NEB
  result (saddle is already correct)
- If it came from decomposing a composite path: run a fresh NEB between
  the relaxed endpoints (the original NEB's "saddle" between two interior
  minima is generally not the real saddle for either elementary segment)

Reuses `run_neb_pair` from `03_run_neb.py` via importlib (digit-prefixed
filename). The cleaner alternative — extracting `run_neb_pair` into a
shared module — was deferred to keep diffs small. If you do refactor,
move both `make_band` and `run_neb_pair` together.

### Step 4 — `04_vibrations.py`

Finite-difference Hessian (step `vibrations.delta`, default 0.01 Å) at:
- each type representative (one Hessian per type — orbit members are
  symmetry-equivalent and have identical frequencies)
- each elementary saddle from step 3.7

Mode classification by physical thresholds, NOT by count:
- imaginary: freq < `-imag_threshold_cm` (default -30 cm⁻¹)
- zero: -imag_threshold_cm ≤ freq ≤ +zero_threshold_cm (default 50 cm⁻¹)
- real: freq > zero_threshold_cm

The threshold approach is critical and was a hard-won fix. The earlier
"drop 6 smallest by |freq|" approach silently swallowed imaginary modes
into the zero bin when minima had soft saddle character, producing
prefactors off by 30+ orders of magnitude. The threshold approach instead
*fails loudly*: pairs with wrong imag/zero counts get nu0 = None and a
diagnostic flag, and are skipped in averaging rather than corrupting it.

For non-linear isolated clusters: 6 zero modes (3 trans + 3 rot) expected.
For periodic systems: 3. Set via `vibrations.n_zero_modes`.

Vineyard prefactor:
```
nu_0 = ( prod nu_i^min real_positive ) /
       ( prod nu_j^saddle real_positive )
```
Computed via log-sum to avoid overflow. Sanity bound: nu0 must be in
[10¹⁰, 10¹⁵] s⁻¹ (typical TST attempt frequency range). Outside → None.

Forward and backward rates:
```
k_fwd(T) = nu_0_fwd * exp(-Ea_fwd / kT)
k_bwd(T) = nu_0_bwd * exp(-Ea_bwd / kT)
```

Filters: barriers < `min_accepted_barrier_eV` (0.05) treated as
non-physical (likely surviving duplicate minima); > `max_accepted_barrier_eV`
(4.0) as dissociative paths.

### Step 5 — `05_summarize.py`

The kMC formula assembled correctly takes some thought, so it's worth
restating:

**Population of type α:**
```
p_α(T) = m_α exp(-ΔE_α / kT) / Z
```
where m_α is the orbit multiplicity (e.g. 6 for apical sites on Mo₆S₈).

**Outflow from one site of type α:**
```
k_out(α; T) = Σ_{β,c} m_{αβc} · k(α→β,c; T)
```
where m_{αβc} is the number of equivalent type-β neighbours through
transition class c around one type-α site.

**Macroscopic diffusion rate:**
```
<k_hop>(T) = Σ_α p_α(T) · k_out(α; T)
```

**Critical edge case for intra-type hops** (α == β): the elementary hop
α→α, viewed from the source, is the same physical channel as the α→α
hop viewed from the destination. So we add only the forward contribution
to outflow[α], not forward + backward. Adding both double-counts.

### Step 9 — `06_visualize.py`

Reads the pipeline outputs and generates `results/report/dashboard.html` —
a self-contained interactive Plotly dashboard. See section 12 for full
details. Run automatically as the last step of `run_all.sh`, or
independently at any time:

```bash
python 06_visualize.py
```

---

## 5. Common operations

### Install dependencies (once on a new machine)

```bash
pip install ase numpy pyyaml matplotlib calorine plotly --break-system-packages
```

`calorine` provides `CPUNEP` (ASE-compatible NEP calculator).
`plotly` generates the self-contained dashboard HTML (embeds ~3 MB of JS inline,
no internet required after install). Plotly 5.x and 6.x both work.

### Run everything from scratch

```bash
rm -rf results/
bash run_all.sh   # 9 steps; last step writes results/report/dashboard.html
```

### Re-run only after a config change to NEB parameters

```bash
rm -rf results/neb results/elementary results/elementary_neb results/vibs results/report
bash run_all.sh
```

(Steps 1, 1.5, and 2 will see their cache and skip.)

### Re-run only the analysis after fixing a kMC bug

```bash
rm -rf results/vibs results/report
bash run_all.sh
```

### Refresh the dashboard without rerunning the pipeline

```bash
python 06_visualize.py
# writes results/report/dashboard.html in a few seconds
```

### Smoke test (no NEP needed, runs in <1 minute)

```bash
python smoke_test.py
```

Uses ASE's EMT calculator on a tiny Cu trimer with H. It exercises every
code path but produces nonsense numbers — only use to verify "does the
pipeline still run end-to-end after my edits".

### Validate against DFT

Recommended pre-flight check before trusting numbers (NOT YET AUTOMATED):
1. Pick one converged path from `results/elementary_neb/<seg_id>/path.xyz`
2. Recompute single-point DFT in the user's normal functional on each
   image
3. Compare profile DFT vs NEP. If barrier height differs by < 50 meV,
   the NEP is fine. 50–100 meV: borderline. > 100 meV: needs active
   learning round (add saddle-region configs to training set, refit).

---

## 6. Configuration reference

All parameters live in `config.yaml`. Edit there, never hardcode in
scripts. The most important ones to be aware of:

| Section | Key | Typical value | Why it matters |
|---|---|---|---|
| `nep` | `potential_file` | path to nep.txt | the trained model |
| `nep` | `device` | `cpu` | GPU only worth it for >50 atoms |
| `geometry` | `cluster_file` | xyz path | the relaxed bare cluster |
| `minima_search` | `dedup_E_tol` | 0.020 | relaxed vs strict; 0.020 handles NEP noise |
| `minima_search` | `dedup_rmsd_tol` | 0.40 | merges H positions differing only by Mo₆ breathing |
| `orbits` | `energy_tol_eV` | 0.005 | symmetric orbit-mates differ by ~10⁻¹⁴; 5 meV is safe |
| `orbits` | `min_distance_from_centre` | 2.5 | filter for endohedral artefacts |
| `graph` | `pair_cutoff` | 5.0 | max H-H distance for considering a transition |
| `graph` | `distance_bucket_AA` | 0.5 | separates cis vs trans neighbours |
| `decompose` | `interior_min_tol_eV` | 0.005 | guards against splitting on FD noise |
| `vibrations` | `n_zero_modes` | 6 | 3 trans + 3 rot for free cluster; 3 for periodic |
| `vibrations` | `imag_threshold_cm` | 30.0 | freq < -30 cm⁻¹ = imaginary; rest is zero/real |
| `analysis` | `k_HER_reference_invs` | 4.0e3 | from microkinetic model at η10 |
| `analysis` | `temperatures` | [300, 350, 400, 500, 700] | Arrhenius coverage |

Don't change tolerances casually. They were tuned to NEP cluster physics
specifically. If NEB or vibration sanity is rejecting too many transitions,
first check that the underlying configurations are reasonable
(visualize `path.xyz` in OVITO/VMD), don't just loosen the filter.

---

## 7. Known pitfalls and how they manifest

### Pitfall: CDN libraries produce a black screen on HPC

The original dashboard used React + Recharts + D3 loaded from CDN. On
the user's HPC cluster (no internet on compute nodes), those libraries
fail to load silently → black screen with no error. The current
`06_visualize.py` uses Python Plotly with embedded JS to avoid this. If
you ever see a blank white or black page when opening the HTML, the fix
is: confirm you're running the current `06_visualize.py`, not an older
version that references CDN scripts.

### Pitfall: ASE NEB needs `neb.k` as an array, not a scalar

ASE 3.23+ stores spring constants per-spring. Passing a scalar to
`NEB(..., k=0.1, ...)` works (it gets broadcast internally), but
overwriting `neb.k = 0.1` after construction breaks `state.spring(i)`
with `'float' object is not subscriptable`. Always pass
`np.full(n_images-1, k_spring)`.

### Pitfall: `idpp_interpolate` needs a non-degenerate band

If you build NEB images all as copies of the start, IDPP fails. Always
do `neb.interpolate(method="linear", apply_constraint=False)` first,
then optionally refine with IDPP.

### Pitfall: `neb.interpolate` in newer ASE requires `apply_constraint`

The default changed; always pass `apply_constraint=False` explicitly.

### Pitfall: digit-prefixed filenames can't be plain-imported

Use `importlib.util.spec_from_file_location` for inter-module imports.
The pattern is in `037_neb_elementary.py`.

### Pitfall: `__name__ == "__main__"` guard required

Each numbered script gets executed as both an entry point (via run_all.sh)
and a module (via importlib from another step). Always wrap `main()` in
`if __name__ == "__main__"`.

### Pitfall: count-based mode classification is unsafe

DON'T classify modes as "the 6 smallest by |freq| are zero, the rest are
real". This silently swallows imaginary modes when minima are slightly
saddle-like. Use threshold-based classification (the current approach).

### Pitfall: "barrier" isn't always a single barrier

Composite NEB paths through interior minima must be decomposed (step 3.5).
Skipping decomposition was the source of inflated k_hop by many orders of
magnitude in early runs.

### Pitfall: intra-orbit hops are physically critical

For Mo₆S₈, long-range H diffusion is dominated by apical→apical hops
between equivalent vertices of the Mo₆ octahedron. These have ΔE = 0
by symmetry. They MUST be included; an implementation that only computes
inter-type transitions misses the dominant channel.

### Pitfall: symmetry orbit double-counting in kMC

For α == β intra-type, add only forward to outflow, not forward + backward.
The "backward" of an intra-type hop is the same physical process viewed
from the destination. Forward + backward double-counts.

### Pitfall: TST rate ceiling

If `<k_hop>` comes out > kT/h ≈ 6·10¹² s⁻¹ at 300 K, something is wrong.
TST gives an upper bound at the prefactor; rates above this violate physics.
Almost always indicates a Vineyard prefactor calculation broke
(check imag/zero mode counts in saddles).

---

## 8. Files known to be sensitive

`06_visualize.py` went through a full rewrite. The current version uses
Python Plotly and generates self-contained HTML with embedded JS. Any version
referencing React, ReactDOM, D3, or Recharts CDN links is the old broken
version. The current architecture: `fig_arrhenius()`, `fig_population()`,
`fig_network()` return `go.Figure` objects; `write_html()` concatenates
them with `include_plotlyjs=(i==0)`.

`04_vibrations.py` has been re-edited several times. The current main()
expects to read from `results/elementary/` and `results/elementary_neb/`,
NOT from `results/neb/` (the latter is the raw output of step 3, before
decomposition). If you see step 4 reading `neb_dir / "index.json"` directly,
that's the old version and will give wrong results.

`05_summarize.py` has analogous concerns. The current version reads
`results/elementary/all_types.json` and `results/vibs/summary.json`,
NOT the original `results/minima/summary.json`. The kMC formula treats
*types*, not raw sites. If you see iteration over `min_summary["minima"]`,
that's the old version.

`utils/alignment.py` has a `RuntimeWarning: Mean of empty slice` when
applied to all-non-Mo-S structures (only happens in smoke_test where Mo
gets monkey-patched to Cu). Ignore in smoke test; never appears in real
runs.

---

## 9. What would Phase 2 look like

If `<k_hop>` comes out within an order of magnitude of `k_HER`, harmonic
TST is no longer good enough. Phase 2 (not yet implemented) would add:

- **Anharmonic ΔF‡(T)**: constrained MD or umbrella sampling along the
  reaction coordinate from the NEB path, integrated to get free-energy
  profile. GPUMD supports the needed ensembles; PLUMED could drive the
  bias.
- **Bennett–Chandler κ**: short MD trajectories from the saddle, in both
  directions, to count actual recrossings. Multiplies the TST rate by κ ∈ (0,1].
- **Quantum corrections**: Wigner formula above T_c (cheap multiplier);
  RPMD or instanton below T_c. T_c ≈ 100-200 K for typical H barriers,
  so room temperature is borderline — Wigner correction is sufficient
  unless k_hop and k_HER are within factor 2.

Don't implement Phase 2 until Phase 1 numbers are in and motivate it.

---

## 10. Where to look for context

- The user's published paper (in his shared docs): explains HER framework,
  microkinetic model, why diffusion matters for Mo₃S₁₃ (paired sulfide
  motifs allow Tafel pathway). Key sections: 2.2 (microkinetic model),
  2.2.6 (Localized intermediates assumption — that's exactly what this
  project tests), 3.3 (Mo₃S₁₃ anomaly).
- Bychkov, Kravtsov, Kruglov, *Nanoscale* **17**, 27233 (2025) for the
  cluster structures themselves.
- GPUMD documentation: github.com/brucefan1983/GPUMD
- calorine documentation for CPUNEP: gitlab.com/materials-modeling/calorine

---

## 11. Communication style with the user

- He's bilingual; he writes Russian, expects technical English in code/comments.
- He validates surprising numbers against physics intuition. Don't assert
  "looks fine" without showing why — give the formula, the bound, the
  comparison.
- When results are wrong, propose diagnosis + concrete next test, not
  generic "let me investigate". He has limited V100 time.
- Don't bury caveats. If a number depends on a fragile assumption, say
  so up front.
- Code first, explanation second. He reads diffs more carefully than prose.

---

## 12. Step 6 — `06_visualize.py`

Generates `results/report/dashboard.html` — a self-contained Plotly dashboard.

### Why Plotly, not React+D3

The original version used React + Recharts + D3 loaded from CDN. On HPC
clusters without internet access (like the user's `an01`), those libraries
silently fail to load, producing a black screen. Plotly's Python library
with `include_plotlyjs=True` embeds the full Plotly.js (~3 MB) directly
in the HTML, making the file permanently self-contained. **No internet
needed after `pip install plotly`.**

### Dependencies

```bash
pip install plotly --break-system-packages   # one-time on the HPC
```

Tested with Plotly 5.x and 6.x. The output HTML works in any modern browser.

### Three-tier fallback

| Data status | Badge colour | What it reads |
|---|---|---|
| `computed` | green | `results/elementary/all_types.json` **and** `results/vibs/summary.json` |
| `partial` | amber | types only, transitions fall back to illustrative |
| `illustrative` | red | neither file found — shows Mo₆S₈ example data |

The fallback is intentional: you can open the dashboard before the pipeline
finishes and see example data, then re-run `python 06_visualize.py` after
computation to get live data. The badge changes colour accordingly.

### Three interactive figures

**Figure 1 — Arrhenius**
- log₁₀(k_fwd) vs 1000/T for every elementary transition
- White dashed line: ⟨k_hop⟩ (Boltzmann average over all types)
- Red dotted horizontal: k_HER reference with label
- Hover: exact T, k, Eₐ, ν₀ per curve
- Static (no slider needed — all T shown as continuous lines)

**Figure 2 — Energy landscape + populations (T slider)**
- Left panel: energy bands, bar width ∝ orbit multiplicity
- Center panel: Boltzmann population p_α(T) per type
- Right panel: contribution p_α · k_out(α) to ⟨k_hop⟩, log scale
- Slider 250–700 K updates center + right panels; title shows ⟨k_hop⟩
  and dominant type at current T

**Figure 3 — Transition graph (T slider)**
- Circular layout: n types arranged in a ring, node size ∝ √(multiplicity)
- Edges: quadratic bezier curves, width ∝ log(k_fwd at T), color = Eₐ
  (green = low barrier → red = high barrier)
- Self-loops (A→A intra-type): rendered as ↺ marker above node
- Hover **node**: type label, description, ΔE, multiplicity, p(T)
- Hover **edge**: from→to, Eₐ(fwd/bwd), multiplicity, ν₀, ω_imag, k_fwd(T)
- Slider 250–700 K updates all edge widths and hover texts simultaneously
  by using Plotly animation frames (8 pre-computed frames for T_SLIDER)

### How animation frames work (important for debugging)

Each Plotly frame specifies which trace indices to update and what new
data to give them. The `traces` list must match `data` list length exactly.
Edge traces are at indices 0..N_edges-1; the node trace is at N_edges+N_self.
If you add a new trace type between edges and nodes, shift node_idx accordingly
or the slider will update the wrong traces.

### Data format expected from pipeline

From `results/elementary/all_types.json`:
```json
{
  "types": [
    {"type_id": 0, "type_label": "A",
     "delta_E_from_lowest_eV": 0.0, "multiplicity": 6,
     "energy_eV": -111.020}
  ]
}
```

From `results/vibs/summary.json`:
```json
{
  "transitions": [
    {"type_alpha": 0, "type_beta": 1,
     "Ea_fwd_eV": 0.24, "Ea_bwd_eV": 0.03,
     "multiplicity": 4,
     "nu0_fwd_invs": 4.2e12, "nu0_bwd_invs": 5.1e12,
     "imag_freq_at_saddle_cm": -287.4,
     "segment_id": "path_A_B_c0_seg0"}
  ]
}
```

Transitions with `nu0_fwd_invs: null` (rejected by Vineyard sanity) are
automatically filtered out and never appear in the dashboard.

### File size

~5.5 MB (Plotly.js ~3 MB + figures). Acceptable for a single-run output.
If size is a concern, use `include_plotlyjs='cdn'` in `write_html()`, but
that requires internet access in the browser.

### To add a fourth figure

1. Write a new `fig_xxx()` function returning a `go.Figure`.
2. Add it to the `figs` list in `main()`.
3. `write_html()` handles any number of figures: first gets embedded JS,
   rest reuse it via `include_plotlyjs=False`.
