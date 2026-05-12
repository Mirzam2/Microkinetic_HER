#!/usr/bin/env python3
"""
Step 3: Run NEB between each pair of minima.

Two-stage protocol per pair:
  (a) Regular NEB (no climbing image) until fmax < fmax_pre_ci.
  (b) Switch on climbing image, refine to fmax_final.

For isolated clusters we set remove_rotation_and_translation=True so that
the path doesn't accumulate spurious rigid-body motion of the whole cluster
between endpoints.

Output, per pair (i, j):
  results/neb/path_<i>_<j>/path.xyz       (full converged band)
  results/neb/path_<i>_<j>/summary.json   (barrier, status, profile)
  results/neb/index.json                  (top-level summary)
"""
from __future__ import annotations
import logging
from pathlib import Path
import sys
import traceback

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.mep.neb import NEB, NEBTools, idpp_interpolate
from ase.optimize import FIRE

sys.path.insert(0, str(Path(__file__).parent))
from nep_calculator import attach_calculator
from utils.io_helpers import setup_logging, load_config, dump_json, load_json, ensure_dir
from utils.alignment import align_backbone

log = logging.getLogger("neb")


def _neb_worker(task):
    """Top-level worker for ProcessPoolExecutor. Must not be a closure."""
    label, start, end_aligned, cfg, out_dir_str = task
    import logging as _log
    _log.basicConfig(
        level=getattr(_log, cfg["io"].get("log_level", "INFO"), _log.INFO),
        format="%(asctime)s [pid=%(process)d] %(name)s %(message)s",
        force=True,
    )
    try:
        result = run_neb_pair(start, end_aligned, cfg, Path(out_dir_str), label)
        return result, None
    except Exception:
        return None, traceback.format_exc()


# ---------------------------------------------------------------------------
def make_band(start: Atoms, end: Atoms, n_images: int,
              interpolation: str, k_spring: float,
              potential_file: str, device: str) -> NEB:
    """
    Build an NEB object with attached calculators on every image.
    Endpoints are deep-copied so we don't mutate user-provided atoms.
    """
    images = [start.copy()]
    for _ in range(n_images - 2):
        images.append(start.copy())
    images.append(end.copy())

    # Attach calculator to every image (NEB needs forces on each)
    for img in images:
        attach_calculator(img, potential_file, device)

    # IMPORTANT: pass k as an array of length (n_images - 1). In ASE 3.23+
    # the NEB class indexes self.k[i] internally for per-spring constants,
    # so a scalar (or post-construction overwrite with a scalar) crashes
    # with "'float' object is not subscriptable".
    k_array = np.full(n_images - 1, float(k_spring))

    neb = NEB(
        images,
        k=k_array,
        climb=False,
        allow_shared_calculator=False,
        remove_rotation_and_translation=True,  # critical for isolated clusters
    )

    # Initial path: always start with linear interpolation, then optionally
    # refine with IDPP. IDPP needs a non-degenerate band as input.
    # apply_constraint=False: even if endpoints had constraints attached,
    # we want a clean geometric interpolation here.
    neb.interpolate(method="linear", apply_constraint=False)
    if interpolation == "idpp":
        # IDPP swaps in its own calculator internally and restores it after.
        # Pass a low max_steps -- this is a pre-conditioner, not the real run.
        idpp_interpolate(neb, traj=None, log=None,
                         fmax=0.05, optimizer=FIRE, steps=50)
    elif interpolation != "linear":
        raise ValueError(f"Unknown interpolation: {interpolation}")

    return neb


def run_neb_pair(start: Atoms, end: Atoms, cfg: dict, out_dir: Path,
                 pair_label: str) -> dict:
    """
    Run NEB for a single pair. Returns a result dict with barrier and status.
    """
    n_images = cfg["neb"]["n_images"]
    pf = cfg["nep"]["potential_file"]
    dev = cfg["nep"]["device"]

    # Stage A: regular NEB
    log.info("[%s] stage A: regular NEB, %d images", pair_label, n_images)
    neb = make_band(
        start, end, n_images,
        cfg["neb"]["interpolation"],
        cfg["neb"]["k_spring"],
        pf, dev,
    )

    opt = FIRE(neb, logfile=None)
    converged_a = opt.run(fmax=cfg["neb"]["fmax_pre_ci"],
                          steps=cfg["neb"]["max_steps_pre_ci"])

    # Stage B: climbing image
    log.info("[%s] stage B: climbing image", pair_label)
    neb.climb = True
    opt = FIRE(neb, logfile=None)
    converged_b = opt.run(fmax=cfg["neb"]["fmax_final"],
                          steps=cfg["neb"]["max_steps_ci"])

    # Collect energies along the band
    energies = np.array([img.get_potential_energy() for img in neb.images])
    e0 = energies[0]
    profile = energies - e0
    saddle_idx = int(np.argmax(profile))
    barrier_fwd = float(profile[saddle_idx])
    barrier_bwd = float(profile[saddle_idx] - profile[-1])

    # Sanity checks
    flags = []
    if not converged_b:
        flags.append("NOT_CONVERGED_CI")
    if saddle_idx == 0 or saddle_idx == len(profile) - 1:
        flags.append("SADDLE_AT_ENDPOINT")
    # Detect intermediate minimum: any interior point that is a local min
    interior_minima = []
    for k in range(1, len(profile) - 1):
        if profile[k] < profile[k - 1] and profile[k] < profile[k + 1]:
            interior_minima.append(k)
    if interior_minima:
        flags.append(f"INTERIOR_MIN_AT_{interior_minima}")
    if barrier_fwd < 0.0:
        flags.append("NEGATIVE_BARRIER")

    # Persist images and profile
    pair_dir = ensure_dir(out_dir / pair_label)
    write(pair_dir / "path.xyz", list(neb.images))
    np.savetxt(pair_dir / "profile.csv",
               np.column_stack([np.arange(len(profile)), energies, profile]),
               header="image_idx,E_eV,deltaE_eV", delimiter=",", comments="")

    saddle_atoms = neb.images[saddle_idx].copy()
    write(pair_dir / "saddle.xyz", saddle_atoms)

    summary = {
        "pair": pair_label,
        "n_images": int(n_images),
        "saddle_image_index": saddle_idx,
        "E_endpoint_start_eV": float(energies[0]),
        "E_endpoint_end_eV": float(energies[-1]),
        "E_saddle_eV": float(energies[saddle_idx]),
        "barrier_forward_eV": barrier_fwd,
        "barrier_backward_eV": barrier_bwd,
        "profile_eV": profile.tolist(),
        "stage_A_converged": bool(converged_a),
        "stage_B_converged": bool(converged_b),
        "flags": flags,
    }
    dump_json(summary, pair_dir / "summary.json")
    log.info("[%s] Ea_fwd=%.3f eV, Ea_bwd=%.3f eV, flags=%s",
             pair_label, barrier_fwd, barrier_bwd, flags or "OK")
    return summary


# ---------------------------------------------------------------------------
def main():
    cfg = load_config()
    setup_logging(cfg["io"]["log_level"])

    res_dir = Path(cfg["io"]["results_dir"])
    minima_dir = res_dir / "minima"
    transitions_file = res_dir / "graph" / "transitions.json"
    out_dir = ensure_dir(res_dir / "neb")

    if not transitions_file.is_file():
        log.error("Missing %s. Run 02_build_graph.py first.", transitions_file)
        return

    graph_data = load_json(transitions_file)
    transitions = graph_data["transitions"]
    log.info("Loaded %d transitions to compute", len(transitions))

    site_files = sorted(minima_dir.glob("site_*.xyz"))
    sites = {}
    for f in site_files:
        # filename: site_NN.xyz -> id NN
        idx = int(f.stem.split("_")[1])
        sites[idx] = read(f)

    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    summaries = []
    tasks = []  # (label, start, end_aligned, transition_dict)

    for t in transitions:
        i = t["rep_site_alpha"]
        j = t["rep_site_beta"]
        label = f"path_{t['label']}"

        if (out_dir / label / "summary.json").is_file():
            log.info("Skipping %s (already done)", label)
            cached = load_json(out_dir / label / "summary.json")
            cached["transition"] = t
            summaries.append(cached)
            continue

        if i not in sites or j not in sites:
            log.error("Missing site %d or %d for %s", i, j, label)
            continue

        start = sites[i]
        end_aligned = align_backbone(sites[j], start)
        tasks.append((label, start, end_aligned, t))

    if tasks:
        n_workers = cfg["neb"].get("n_workers", 0) or os.cpu_count() or 4
        n_workers = min(n_workers, len(tasks))
        log.info("Running %d NEB paths with %d workers", len(tasks), n_workers)

        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            future_to_meta = {
                pool.submit(_neb_worker, (lbl, s, e, cfg, str(out_dir))): (lbl, t)
                for lbl, s, e, t in tasks
            }
            for fut in as_completed(future_to_meta):
                lbl, t = future_to_meta[fut]
                result, err = fut.result()
                if err:
                    log.error("[%s] FAILED:\n%s", lbl, err)
                    summaries.append({
                        "pair": lbl, "transition": t,
                        "flags": ["EXCEPTION"], "error": err,
                    })
                else:
                    result["transition"] = t
                    summaries.append(result)

    dump_json({"n_transitions": len(transitions), "summaries": summaries},
              out_dir / "index.json")
    log.info("Wrote %s", out_dir / "index.json")

    successful = [s for s in summaries if "EXCEPTION" not in s.get("flags", [])
                  and "barrier_forward_eV" in s]
    if successful:
        Eas = [s["barrier_forward_eV"] for s in successful]
        log.info("Forward barriers: min=%.3f, max=%.3f, mean=%.3f eV",
                 min(Eas), max(Eas), float(np.mean(Eas)))


if __name__ == "__main__":
    main()
