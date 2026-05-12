#!/usr/bin/env python3
"""
Step 3.7: Re-run NEB on each elementary segment.

After 035_decompose_paths.py we have a clean list of elementary
(min → saddle → min) hops, each with already-relaxed endpoint geometries.
A composite original NEB path through k interior minima yields k+1
elementary segments. Each one needs its own NEB to find the real saddle
geometry (the saddle on the original path between two interior minima
is generally NOT the right saddle to use — it could be on the wrong
side of an intermediate basin or smeared by the band).

For segments that came from a non-composite path, we copy the existing
NEB result rather than rerunning (the saddle is already correct).

Output:
  results/elementary_neb/<segment_id>/path.xyz
  results/elementary_neb/<segment_id>/saddle.xyz
  results/elementary_neb/<segment_id>/summary.json
  results/elementary_neb/index.json
"""
from __future__ import annotations
import logging
import shutil
from pathlib import Path
import sys
import traceback

import numpy as np
from ase import Atoms
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).parent))
from utils.io_helpers import (
    setup_logging, load_config, dump_json, load_json, ensure_dir
)
from utils.alignment import align_backbone

# Reuse the same NEB pair runner from step 3
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "neb_runner", str(Path(__file__).parent / "03_run_neb.py")
)
_neb_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_neb_module)
run_neb_pair = _neb_module.run_neb_pair

log = logging.getLogger("elementary_neb")


def _elem_worker(task):
    """Top-level worker for ProcessPoolExecutor. Handles both copy and re-NEB."""
    seg, cfg, out_dir_str, neb_in_str = task
    import logging as _log
    _log.basicConfig(
        level=getattr(_log, cfg["io"].get("log_level", "INFO"), _log.INFO),
        format="%(asctime)s [pid=%(process)d] %(name)s %(message)s",
        force=True,
    )
    seg_id = seg["segment_id"]
    out_dir = Path(out_dir_str)
    out_seg = out_dir / seg_id

    if not seg["is_composite_segment"]:
        src = Path(neb_in_str) / seg["source_path"]
        try:
            s = copy_existing_neb(src, out_seg)
            return s, None
        except Exception:
            return None, traceback.format_exc()

    # Composite segment: load endpoints and run fresh NEB
    try:
        start = read(seg["endpoint_start_xyz"])
        end = read(seg["endpoint_end_xyz"])
    except Exception:
        return None, traceback.format_exc()

    end_aligned = align_backbone(end, start)

    max_hh = cfg["decompose"].get("max_h_h_endpoint_dist_AA", 5.0)
    hh = _h_h_dist(start, end_aligned)
    if hh > max_hh:
        return {"pair": seg_id, "flags": ["H_ENDPOINTS_TOO_FAR"]}, None

    try:
        s = run_neb_pair(start, end_aligned, cfg, out_dir, seg_id)

        profile = s.get("profile_eV", [])
        if profile:
            interior_tol = cfg["decompose"].get("interior_min_tol_eV", 0.005)
            if _find_interior_minima(profile, e_tol=interior_tol):
                s.setdefault("flags", [])
                if "STILL_COMPOSITE" not in s["flags"]:
                    s["flags"].append("STILL_COMPOSITE")
                dump_json(s, out_dir / seg_id / "summary.json")

        return s, None
    except Exception:
        return None, traceback.format_exc()


def _h_h_dist(a: "Atoms", b: "Atoms") -> float:
    """Distance between the H atoms (last atom) of two structures."""
    return float(np.linalg.norm(
        a.get_positions()[-1] - b.get_positions()[-1]
    ))


def _find_interior_minima(profile, e_tol: float = 0.005) -> list:
    """Indices of interior images that are local minima of the energy profile."""
    interior = []
    n = len(profile)
    for k in range(1, n - 1):
        if profile[k] < profile[k - 1] - e_tol and profile[k] < profile[k + 1] - e_tol:
            interior.append(k)
    return interior


def copy_existing_neb(src_dir: Path, dst_dir: Path) -> dict:
    """For non-composite segments: just copy the original NEB outputs."""
    ensure_dir(dst_dir)
    for fname in ("path.xyz", "saddle.xyz", "profile.csv", "summary.json"):
        src = src_dir / fname
        if src.is_file():
            shutil.copy2(src, dst_dir / fname)
    return load_json(dst_dir / "summary.json")


def main():
    cfg = load_config()
    setup_logging(cfg["io"]["log_level"])

    res = Path(cfg["io"]["results_dir"])
    elem_in = res / "elementary"
    neb_in = res / "neb"
    out_dir = ensure_dir(res / "elementary_neb")

    seg_data = load_json(elem_in / "segments.json")
    segments = seg_data["segments"]
    log.info("Processing %d elementary segments", len(segments))

    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed

    summaries = []
    tasks = []  # segments that need work (not cached)

    for seg in segments:
        seg_id = seg["segment_id"]
        out_seg = out_dir / seg_id

        if (out_seg / "summary.json").is_file():
            log.info("Skipping %s (cached)", seg_id)
            cached = load_json(out_seg / "summary.json")
            cached["segment"] = seg
            summaries.append(cached)
            continue

        tasks.append(seg)

    if tasks:
        n_workers = cfg["neb"].get("n_workers", 0) or os.cpu_count() or 4
        # Non-composite tasks are fast (disk copy); composite ones run NEB.
        # Count only composite to decide on worker count.
        n_composite = sum(1 for s in tasks if s["is_composite_segment"])
        n_workers = min(n_workers, max(n_composite, 1))
        log.info("Processing %d segments (%d composite) with %d workers",
                 len(tasks), n_composite, n_workers)

        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            future_to_seg = {
                pool.submit(_elem_worker, (seg, cfg, str(out_dir), str(neb_in))): seg
                for seg in tasks
            }
            for fut in as_completed(future_to_seg):
                seg = future_to_seg[fut]
                seg_id = seg["segment_id"]
                result, err = fut.result()
                if err:
                    log.error("[%s] FAILED:\n%s", seg_id, err)
                    summaries.append({
                        "pair": seg_id, "segment": seg,
                        "flags": ["EXCEPTION"], "error": err,
                    })
                else:
                    if result is None:
                        log.error("[%s] worker returned None without traceback", seg_id)
                        summaries.append({
                            "pair": seg_id, "segment": seg,
                            "flags": ["EXCEPTION"], "error": "worker returned None",
                        })
                    else:
                        result["segment"] = seg
                        flags = result.get("flags", [])
                        if "H_ENDPOINTS_TOO_FAR" in flags:
                            log.warning("[%s] H-H endpoint too far — skipped", seg_id)
                        elif "STILL_COMPOSITE" in flags:
                            log.warning("[%s] re-NEB still composite", seg_id)
                        summaries.append(result)

    dump_json({
        "n_segments": len(segments),
        "n_processed": len(summaries),
        "summaries": summaries,
    }, out_dir / "index.json")
    log.info("Wrote %s", out_dir / "index.json")

    successful = [s for s in summaries
                  if "barrier_forward_eV" in s
                  and "EXCEPTION" not in s.get("flags", [])]
    if successful:
        Eas = [s["barrier_forward_eV"] for s in successful]
        log.info("Elementary forward barriers: min=%.3f, max=%.3f, mean=%.3f eV",
                 min(Eas), max(Eas), float(np.mean(Eas)))


if __name__ == "__main__":
    main()
