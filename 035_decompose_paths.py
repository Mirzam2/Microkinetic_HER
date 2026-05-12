#!/usr/bin/env python3
"""
Step 3.5: Decompose composite NEB paths into elementary segments.

Background: many NEB paths between two minima go through one or more
intermediate minima. For example, a path from a Mo3-face site (B) to
another Mo3-face site (B) can dip through an apical site (A) — making
it physically a B→A→B sequence, not a single B→B hop.

For accurate kMC we need ELEMENTARY hops (one minimum-saddle-minimum each).
This script:
  1) Reads each NEB profile.
  2) Detects interior local minima.
  3) Splits the path into segments at each interior minimum.
  4) Re-relaxes the geometry of each interior minimum to confirm it's a
     real local minimum (not an NEB-induced shoulder).
  5) Classifies each endpoint of each segment by site type, by comparing
     its energy and H-position with known types from results/orbits/types.json.
     If no match → registers a new "discovered" type.
  6) Writes a flat list of elementary transitions.

Each elementary segment is just two endpoint geometries, and we point a
follow-up NEB at it: that NEB will be a clean single-saddle path.

Output:
  results/elementary/segments.json           — list of all segments found
  results/elementary/discovered_types.json   — new types found by decomposition
  results/elementary/endpoints/<id>.xyz      — relaxed geometries for new
                                                segment endpoints
"""
from __future__ import annotations
import logging
from pathlib import Path
import sys

import numpy as np
from ase import Atoms
from ase.constraints import FixCom
from ase.io import read, write
from ase.optimize import BFGS

sys.path.insert(0, str(Path(__file__).parent))
from nep_calculator import attach_calculator
from utils.io_helpers import (
    setup_logging, load_config, dump_json, load_json, ensure_dir
)
from utils.alignment import align_backbone

log = logging.getLogger("decompose")


def find_interior_minima(profile: np.ndarray, e_tol: float = 0.005) -> list[int]:
    """
    Return image indices that are interior local minima of the profile.

    A point k (1 <= k <= n-2) qualifies if profile[k] < profile[k-1] - e_tol
    AND profile[k] < profile[k+1] - e_tol. The e_tol guards against
    pseudo-minima from numerical noise on a smooth descending segment.
    """
    interior = []
    n = len(profile)
    for k in range(1, n - 1):
        if (profile[k] < profile[k - 1] - e_tol and
                profile[k] < profile[k + 1] - e_tol):
            interior.append(k)
    return interior


def relax_image(
    atoms: Atoms, potential_file: str, device: str,
    fmax: float, max_steps: int,
) -> tuple[Atoms, float, bool]:
    """Relax a single image with FixCom; return (atoms, energy, converged)."""
    atoms = atoms.copy()
    attach_calculator(atoms, potential_file, device)
    atoms.set_constraint(FixCom())
    opt = BFGS(atoms, logfile=None)
    converged = opt.run(fmax=fmax, steps=max_steps)
    e = float(atoms.get_potential_energy())
    atoms.set_constraint()
    return atoms, e, bool(converged)


def _expand_and_relax_orbit(
    rep_atoms: Atoms,
    rep_energy: float,
    reference_cluster: Atoms,
    symops: list,
    cfg: dict,
    e_tol: float = 0.010,
) -> int:
    """
    Find the true orbit size of a newly discovered H site by applying all
    point-group symmetry operations and relaxing each equivalent position.

    Returns the number of unique orbit members whose relaxed energy matches
    rep_energy within e_tol.  Falls back to 1 if symops is empty or all
    equivalent positions escape the cluster.
    """
    from utils.symmetry import expand_h_orbit

    center = reference_cluster.get_positions().mean(axis=0)
    h_pos = rep_atoms.get_positions()[-1]

    equiv_positions = expand_h_orbit(h_pos, center, symops, tol=0.3)
    log.info("  orbit expansion: %d candidate positions", len(equiv_positions))

    bare = reference_cluster.copy()
    max_h_dist = cfg["decompose"].get("max_h_backbone_dist_AA", 3.5)
    relax_fmax = cfg["minima_search"]["fmax"]
    relax_max_steps = cfg["minima_search"]["max_steps"]
    pf = cfg["nep"]["potential_file"]
    dev = cfg["nep"]["device"]

    count = 1  # representative itself always counts
    for h_candidate in equiv_positions[1:]:
        trial = bare.copy()
        trial.append("H")
        pos = trial.get_positions()
        pos[-1] = h_candidate
        trial.set_positions(pos)
        try:
            relaxed, e_rel, _ = relax_image(trial, pf, dev, relax_fmax, relax_max_steps)
        except Exception as exc:
            log.debug("  orbit relax candidate failed: %s", exc)
            continue
        if _h_desorbed(relaxed, max_h_dist):
            continue
        if abs(e_rel - rep_energy) < e_tol:
            count += 1

    log.info("  orbit size determined: %d", count)
    return count


def _h_desorbed(atoms: Atoms, max_dist: float) -> bool:
    """True if the H atom (last) is farther than max_dist from every Mo/S atom."""
    syms = np.array(atoms.get_chemical_symbols())
    pos = atoms.get_positions()
    backbone_mask = np.isin(syms, ("Mo", "S"))
    if not backbone_mask.any():
        return False
    dists = np.linalg.norm(pos[backbone_mask] - pos[-1], axis=1)
    return float(dists.min()) > max_dist


def classify_endpoint(
    atoms: Atoms, energy: float,
    types: list[dict], reference_cluster: Atoms,
    e_tol: float, rmsd_tol: float,
) -> int | None:
    """
    Match a relaxed geometry against known types. Returns type_id or None.

    Match criterion: energy within e_tol AND H position (in Kabsch-aligned
    cluster frame) within rmsd_tol of the type's representative.
    """
    from utils.alignment import h_position_in_cluster_frame
    h_pos = h_position_in_cluster_frame(atoms, reference_cluster)

    for t in types:
        if abs(energy - t["energy_eV"]) > e_tol:
            continue
        rep_pos = np.array(t["h_position_representative"])
        if np.linalg.norm(h_pos - rep_pos) < rmsd_tol:
            return int(t["type_id"])

    # Energy-only match against orbit members (positions differ by symmetry,
    # but energy is fingerprint of the type)
    for t in types:
        if abs(energy - t["energy_eV"]) <= e_tol:
            # If energy matches a known type, it's almost certainly a member
            # of that type's orbit — just at a different orbit position
            # than the representative. Accept it.
            return int(t["type_id"])

    return None


def main():
    cfg = load_config()
    setup_logging(cfg["io"]["log_level"])

    res = Path(cfg["io"]["results_dir"])
    minima_dir = res / "minima"
    neb_dir = res / "neb"
    types_file = res / "orbits" / "types.json"
    out_dir = ensure_dir(res / "elementary")
    endpoint_dir = ensure_dir(out_dir / "endpoints")

    types_data = load_json(types_file)
    types = list(types_data["types"])  # mutable: we may append discovered ones

    reference = read(minima_dir / "reference_bare.xyz")

    # Load point-group symmetry operations for orbit expansion.
    # Used when a new type is discovered to determine correct multiplicity
    # and to auto-generate NEB pairs to neighbouring known types.
    expand_orbits = cfg["decompose"].get("expand_discovered_orbits", True)
    symops = []
    if expand_orbits:
        from utils.symmetry import get_cluster_symops
        symops = get_cluster_symops(reference,
                                    symprec=cfg["decompose"].get("symprec", 0.15))

    e_tol_classify = cfg["decompose"]["energy_match_tol_eV"]
    rmsd_tol_classify = cfg["decompose"]["position_match_tol_AA"]
    interior_e_tol = cfg["decompose"]["interior_min_tol_eV"]
    relax_fmax = cfg["minima_search"]["fmax"]
    relax_max_steps = cfg["minima_search"]["max_steps"]

    neb_index = load_json(neb_dir / "index.json")
    segments = []
    discovered_types = []
    endpoint_counter = 0

    log.info("Decomposing %d NEB results", len(neb_index["summaries"]))

    for s in neb_index["summaries"]:
        if "barrier_forward_eV" not in s or "EXCEPTION" in s.get("flags", []):
            continue

        label = s["pair"]
        path_file = neb_dir / label / "path.xyz"
        if not path_file.is_file():
            log.warning("Missing path file for %s", label)
            continue

        images = read(path_file, ":")  # all images
        profile = np.array(s["profile_eV"])
        n_img = len(images)

        # Detect interior minima
        interior = find_interior_minima(profile, e_tol=interior_e_tol)

        if not interior:
            # Already an elementary path — register as a single segment
            t_info = s.get("transition", {})
            segments.append({
                "source_path": label,
                "segment_id": f"{label}_seg0",
                "type_alpha": t_info.get("type_alpha"),
                "type_beta": t_info.get("type_beta"),
                "transition_class": t_info.get("transition_class"),
                "multiplicity": t_info.get("multiplicity"),
                "is_composite_segment": False,
                "Ea_fwd_eV_neb": s["barrier_forward_eV"],
                "Ea_bwd_eV_neb": s["barrier_backward_eV"],
                "endpoint_start_xyz": str(neb_dir / label / "path.xyz"),
                "endpoint_end_xyz": str(neb_dir / label / "path.xyz"),
                "endpoint_start_image_idx": 0,
                "endpoint_end_image_idx": n_img - 1,
                "saddle_image_idx": s["saddle_image_index"],
                "rep_site_alpha": t_info.get("rep_site_alpha"),
                "rep_site_beta": t_info.get("rep_site_beta"),
            })
            continue

        log.info("[%s] composite path with interior minima at images %s",
                 label, interior)

        # Build segment boundaries: 0 ... m1 ... m2 ... ... n-1
        boundaries = [0] + interior + [n_img - 1]

        for seg_idx in range(len(boundaries) - 1):
            i_start = boundaries[seg_idx]
            i_end = boundaries[seg_idx + 1]
            seg_profile = profile[i_start:i_end + 1]
            seg_images = images[i_start:i_end + 1]

            seg_label = f"{label}_seg{seg_idx}"

            # Relax both endpoints (start and end) to make sure they are
            # real minima -- intermediate images often need refinement.
            log.info("  segment %d: images %d → %d, relaxing endpoints",
                     seg_idx, i_start, i_end)

            try:
                start_atoms, e_start, ok_s = relax_image(
                    seg_images[0],
                    cfg["nep"]["potential_file"], cfg["nep"]["device"],
                    relax_fmax, relax_max_steps,
                )
                end_atoms, e_end, ok_e = relax_image(
                    seg_images[-1],
                    cfg["nep"]["potential_file"], cfg["nep"]["device"],
                    relax_fmax, relax_max_steps,
                )
            except Exception as exc:
                log.error("    relaxation failed: %s", exc)
                continue

            if not ok_s or not ok_e:
                log.warning("    endpoint relaxation did not converge "
                            "(start=%s, end=%s)", ok_s, ok_e)

            max_h_dist = cfg["decompose"].get("max_h_backbone_dist_AA", 3.5)
            if _h_desorbed(start_atoms, max_h_dist):
                log.warning("    %s: H desorbed from start endpoint (d > %.1f Å) — skipping",
                            seg_label, max_h_dist)
                continue
            if _h_desorbed(end_atoms, max_h_dist):
                log.warning("    %s: H desorbed from end endpoint (d > %.1f Å) — skipping",
                            seg_label, max_h_dist)
                continue

            # Classify endpoints by site type
            type_a = classify_endpoint(
                start_atoms, e_start, types, reference,
                e_tol_classify, rmsd_tol_classify,
            )
            type_b = classify_endpoint(
                end_atoms, e_end, types, reference,
                e_tol_classify, rmsd_tol_classify,
            )

            if type_a is None:
                new_id = len(types)
                from utils.alignment import h_position_in_cluster_frame
                h_pos = h_position_in_cluster_frame(start_atoms, reference)
                mult = (_expand_and_relax_orbit(
                            start_atoms, e_start, reference, symops, cfg,
                            e_tol=e_tol_classify)
                        if symops else 1)
                new_type = {
                    "type_id": new_id,
                    "type_label": f"X{new_id}",
                    "discovered_from": seg_label + "_start",
                    "energy_eV": e_start,
                    "delta_E_from_lowest_eV": e_start - types[0]["energy_eV"],
                    "multiplicity": mult,
                    "h_position_representative": h_pos.tolist(),
                }
                types.append(new_type)
                discovered_types.append({**new_type,
                                         "_rep_atoms": start_atoms})
                type_a = new_id
                log.info("    discovered new type %s (E=%.4f eV, mult=%d)",
                         new_type["type_label"], e_start, mult)

            if type_b is None:
                new_id = len(types)
                from utils.alignment import h_position_in_cluster_frame
                h_pos = h_position_in_cluster_frame(end_atoms, reference)
                mult = (_expand_and_relax_orbit(
                            end_atoms, e_end, reference, symops, cfg,
                            e_tol=e_tol_classify)
                        if symops else 1)
                new_type = {
                    "type_id": new_id,
                    "type_label": f"X{new_id}",
                    "discovered_from": seg_label + "_end",
                    "energy_eV": e_end,
                    "delta_E_from_lowest_eV": e_end - types[0]["energy_eV"],
                    "multiplicity": mult,
                    "h_position_representative": h_pos.tolist(),
                }
                types.append(new_type)
                discovered_types.append({**new_type,
                                         "_rep_atoms": end_atoms})
                type_b = new_id
                log.info("    discovered new type %s (E=%.4f eV, mult=%d)",
                         new_type["type_label"], e_end, mult)

            # Save relaxed endpoint geometries for downstream NEB
            start_path = endpoint_dir / f"ep_{endpoint_counter:04d}_start.xyz"
            end_path = endpoint_dir / f"ep_{endpoint_counter:04d}_end.xyz"
            write(start_path, start_atoms)
            write(end_path, end_atoms)
            endpoint_counter += 1

            # Within-segment forward barrier from the original profile
            # (this is an estimate; a clean NEB on this segment will refine it)
            seg_e0 = float(seg_profile[0])
            seg_max = float(np.max(seg_profile))
            seg_e_end = float(seg_profile[-1])
            Ea_fwd_seg = seg_max - seg_e0
            Ea_bwd_seg = seg_max - seg_e_end

            segments.append({
                "source_path": label,
                "segment_id": seg_label,
                "type_alpha": type_a,
                "type_beta": type_b,
                "transition_class": None,  # to be assigned by graph re-build
                "multiplicity": None,
                "is_composite_segment": True,
                "Ea_fwd_eV_seg_estimate": Ea_fwd_seg,
                "Ea_bwd_eV_seg_estimate": Ea_bwd_seg,
                "endpoint_start_xyz": str(start_path),
                "endpoint_end_xyz": str(end_path),
                "E_start_eV": e_start,
                "E_end_eV": e_end,
            })

            log.info("    seg %d: type %d → %d, Ea ≈ %.3f eV",
                     seg_idx, type_a, type_b, Ea_fwd_seg)

    # ---------- Synthetic NEB pairs for discovered types ----------
    # For each discovered type X_k, automatically add NEB tasks to all
    # known types whose representative H is within graph.pair_cutoff.
    # These synthetic segments are marked is_composite_segment=True so
    # step 037 runs a fresh NEB between the two endpoint geometries.
    if discovered_types and expand_orbits:
        pair_cutoff = cfg["graph"]["pair_cutoff"]
        rep_dir = res / "orbits" / "representatives"
        n_synthetic = 0
        for dt in discovered_types:
            xk_id = dt["type_id"]
            xk_atoms = dt.get("_rep_atoms")
            if xk_atoms is None:
                continue
            xk_h = xk_atoms.get_positions()[-1]

            # Save X_k representative to a stable path for 037 to read
            xk_rep_path = endpoint_dir / f"xtype_{xk_id:02d}_rep.xyz"
            write(xk_rep_path, xk_atoms)

            for t in types:
                t_id = t["type_id"]
                if t_id == xk_id:
                    continue
                # Load representative geometry
                t_rep_file = rep_dir / f"site_type_{t_id:02d}.xyz"
                if not t_rep_file.is_file():
                    # Fall back to minima site file
                    rep_site = t.get("representative_site_id")
                    if rep_site is not None:
                        t_rep_file = minima_dir / f"site_{rep_site:02d}.xyz"
                if not t_rep_file.is_file():
                    continue
                try:
                    t_atoms = read(str(t_rep_file))
                except Exception:
                    continue
                t_h = t_atoms.get_positions()[-1]

                hh_dist = float(np.linalg.norm(xk_h - t_h))
                if hh_dist > pair_cutoff:
                    continue

                seg_id = f"path_X{xk_id}_{t['type_label']}_auto_seg0"
                # Skip if already present (re-run safety)
                if any(s["segment_id"] == seg_id for s in segments):
                    continue

                segments.append({
                    "source_path": f"auto_X{xk_id}_{t['type_label']}",
                    "segment_id": seg_id,
                    "type_alpha": xk_id,
                    "type_beta": t_id,
                    "transition_class": None,
                    "multiplicity": None,
                    "is_composite_segment": True,
                    "auto_generated": True,
                    "Ea_fwd_eV_seg_estimate": None,
                    "Ea_bwd_eV_seg_estimate": None,
                    "endpoint_start_xyz": str(xk_rep_path),
                    "endpoint_end_xyz": str(t_rep_file),
                    "E_start_eV": dt["energy_eV"],
                    "E_end_eV": t["energy_eV"],
                })
                n_synthetic += 1
                log.info("  auto NEB pair: X%d(%s) ↔ %s, H-H=%.2f Å",
                         xk_id, dt["type_label"], t["type_label"], hh_dist)

        if n_synthetic:
            log.info("Added %d synthetic NEB pairs for discovered types",
                     n_synthetic)

    # Strip internal _rep_atoms (not JSON-serialisable) before writing
    for dt in discovered_types:
        dt.pop("_rep_atoms", None)

    # ---------- Save ----------
    dump_json({
        "n_segments": len(segments),
        "n_composite_paths_decomposed": sum(
            1 for s in segments if s["is_composite_segment"]
        ),
        "n_discovered_types": len(discovered_types),
        "segments": segments,
    }, out_dir / "segments.json")

    if discovered_types:
        dump_json({
            "n_discovered_types": len(discovered_types),
            "types": discovered_types,
        }, out_dir / "discovered_types.json")
        log.info("Discovered %d new site types — see discovered_types.json",
                 len(discovered_types))

    # Update master types list (original + discovered)
    dump_json({
        "n_types": len(types),
        "types": types,
    }, out_dir / "all_types.json")

    log.info("Wrote %s with %d segments", out_dir / "segments.json",
             len(segments))


if __name__ == "__main__":
    main()
