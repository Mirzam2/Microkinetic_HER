#!/usr/bin/env python3
"""
Smoke test for the Phase 1 pipeline using EMT instead of NEP.

We can't install NEP without GPUMD here, but EMT is shipped with ASE
and lets us verify that all pipeline plumbing actually works end-to-end:
geometry preparation, relaxation, dedup, NEB, vibrations, rates, plots.

This test uses 4-atom Cu cluster + H. It's silly chemistry but exactly
the same code paths as the real Mo6S8 + H run.
"""
import sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

# ---- Monkey-patch nep_calculator to return EMT ------------------------------
import nep_calculator
from ase.calculators.emt import EMT

def fake_make_calculator(potential_file=None, device="cpu"):
    return EMT()

nep_calculator.make_calculator = fake_make_calculator
nep_calculator.attach_calculator = lambda atoms, *a, **kw: (
    setattr(atoms, "calc", EMT()) or atoms
)

# ---- Now build a fake config and a fake bare cluster ------------------------
import numpy as np
from ase import Atoms
from ase.io import write
import yaml

# Tiny Cu trimer in xz plane
cluster = Atoms("Cu3",
                positions=[[0.0, 0.0, 0.0],
                           [2.5, 0.0, 0.0],
                           [1.25, 0.0, 2.17]])
write(HERE / "test_cu3.xyz", cluster)

# Override the chemical-symbol heuristic in step 1 so it works with Cu/H:
# we'll trick generate_h_starts by treating Cu as "S" temporarily.
# Easiest: monkeypatch the symbol arrays. Cleaner: just use a Cu-S replacement.
# For simplicity in this smoke test, we replace Cu->Mo so the heuristic fires.
cluster_mock = Atoms("Mo3",
                     positions=cluster.get_positions())
write(HERE / "test_mock.xyz", cluster_mock)

config = {
    "nep": {"potential_file": "ignored", "device": "cpu"},
    "geometry": {"cluster_file": str(HERE / "test_mock.xyz"), "vacuum": 8.0},
    "minima_search": {
        "h_above_atom": {"Mo": 1.7},
        "h_above_default": 1.5,
        "h_above_bridge": 1.0,
        "bridge_cutoff": 4.0, "fmax": 0.05, "max_steps": 200,
        "binding_filter_eV": 5.0,  # lax for EMT test (no real binding)
        "dedup_E_tol": 0.005, "dedup_rmsd_tol": 0.2,
    },
    "orbits": {
        "energy_tol_eV": 0.005,
        "min_distance_from_centre": 0.5,  # tiny for tiny test cluster
    },
    "graph": {"pair_cutoff": 5.0, "distance_bucket_AA": 0.5},
    "neb": {
        "n_images": 5, "k_spring": 0.1,
        "fmax_pre_ci": 0.15, "fmax_final": 0.08,
        "max_steps_pre_ci": 100, "max_steps_ci": 100,
        "interpolation": "linear",
    },
    "decompose": {
        "interior_min_tol_eV": 0.005,
        "energy_match_tol_eV": 0.05,
        "position_match_tol_AA": 0.5,
    },
    "vibrations": {
        "delta": 0.02,
        "n_zero_modes": 6,
        "imag_threshold_cm": 30.0,
        "zero_threshold_cm": 80.0,
        "min_accepted_barrier_eV": 0.01,  # lax for test
        "max_accepted_barrier_eV": 5.0,
    },
    "analysis": {
        "temperatures": [300, 500],
        "k_HER_reference_invs": 1.0e3, "k_HER_eta_label": "test",
    },
    "io": {"results_dir": str(HERE / "smoke_results"), "log_level": "INFO"},
}
with open(HERE / "smoke_config.yaml", "w") as f:
    yaml.safe_dump(config, f)

# Patch utils.io_helpers.load_config to point at our smoke config
from utils import io_helpers
_orig_load = io_helpers.load_config
io_helpers.load_config = lambda *a, **kw: yaml.safe_load(
    open(HERE / "smoke_config.yaml")
)

# ---- Run each step ----------------------------------------------------------
import importlib
import logging
logging.basicConfig(level=logging.INFO,
                    format="[%(name)s] %(message)s")

# We need to override the cluster-symbol heuristic. EMT actually doesn't
# support Mo, so we substitute Cu/Au at runtime via a wrapper.
# Approach: monkeypatch `attach_calculator` to set Cu masses + EMT support.
# Trick: replace 'Mo' with 'Cu' inside any Atoms before calc attach.
def attach_emt(atoms, *a, **kw):
    # EMT supports H, Al, Cu, Ag, Au, Ni, Pd, Pt: substitute Mo->Cu so EMT works
    syms = atoms.get_chemical_symbols()
    new = ["Cu" if s == "Mo" else s for s in syms]
    atoms.set_chemical_symbols(new)
    atoms.calc = EMT()
    return atoms

nep_calculator.attach_calculator = attach_emt

try:
    import runpy

    print("\n>>> step 1: find minima")
    runpy.run_path(str(HERE / "01_find_minima.py"), run_name="__main__")

    print("\n>>> step 1.5: classify sites into types")
    runpy.run_path(str(HERE / "015_classify_sites.py"), run_name="__main__")

    print("\n>>> step 2: build type-resolved graph")
    runpy.run_path(str(HERE / "02_build_graph.py"), run_name="__main__")

    print("\n>>> step 3: NEB on type representatives")
    runpy.run_path(str(HERE / "03_run_neb.py"), run_name="__main__")

    print("\n>>> step 3.5: decompose composite paths")
    runpy.run_path(str(HERE / "035_decompose_paths.py"), run_name="__main__")

    print("\n>>> step 3.7: NEB on elementary segments")
    runpy.run_path(str(HERE / "037_neb_elementary.py"), run_name="__main__")

    print("\n>>> step 4: vibrations")
    runpy.run_path(str(HERE / "04_vibrations.py"), run_name="__main__")

    print("\n>>> step 5: summarize")
    runpy.run_path(str(HERE / "05_summarize.py"), run_name="__main__")

    print("\n=== SMOKE TEST PASSED ===")
except Exception:
    import traceback
    traceback.print_exc()
    print("\n=== SMOKE TEST FAILED ===")
    sys.exit(1)
