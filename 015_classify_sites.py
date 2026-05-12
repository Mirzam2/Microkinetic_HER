#!/usr/bin/env python3
"""
Step 1.5: Classify minima into symmetry orbits (= site types).

Approach: minima belonging to the same orbit of the cluster's point group
have *identical* energies up to numerical noise (~10^-12 eV in NEP).
We therefore group by energy with a tight tolerance, which is much more
reliable than trying to detect the symmetry group itself.

Each resulting "type" represents one physically distinct site, with an
attached multiplicity (orbit size). All downstream NEB / vibration work
uses one representative per type, drastically reducing the number of
calculations needed (from O(n_minima^2) pairs to O(n_types^2)).

Output:
  results/orbits/types.json
  results/orbits/representatives/site_type_<type_id>.xyz
"""
from __future__ import annotations
import logging
from pathlib import Path
import sys

import numpy as np
from ase.io import read, write

sys.path.insert(0, str(Path(__file__).parent))
from utils.io_helpers import (
    setup_logging, load_config, dump_json, load_json, ensure_dir
)

log = logging.getLogger("classify")


def group_by_energy(energies: np.ndarray, e_tol: float) -> list[list[int]]:
    """
    Greedy clustering: walk through minima sorted by energy, start a new
    group whenever the energy gap to the previous member exceeds e_tol.

    This is robust because we expect orbit-mates to be identical to ~1e-12
    eV; any gap >> that signals a different physical type.
    """
    order = np.argsort(energies)
    groups: list[list[int]] = []
    current: list[int] = []
    last_e = None
    for idx in order:
        e = energies[idx]
        if last_e is None or abs(e - last_e) > e_tol:
            if current:
                groups.append(current)
            current = [int(idx)]
        else:
            current.append(int(idx))
        last_e = e
    if current:
        groups.append(current)
    return groups


def filter_endohedral_sites(
    h_positions: np.ndarray, cluster_centre: np.ndarray,
    backbone_positions: np.ndarray, min_outside_distance: float,
) -> np.ndarray:
    """
    Return a boolean mask: True for sites that are 'outside' the cluster.

    Heuristic: a real surface site has H at distance >= min_outside_distance
    from the cluster centre AND closer to some backbone atom than to the
    centre. Endohedral sites (like the buggy site 62) sit AT the centre or
    are surrounded by backbone atoms on all sides.

    For a more rigorous filter we'd compute a convex-hull membership test;
    this simpler distance-based heuristic catches the obvious cases.
    """
    n = len(h_positions)
    mask = np.ones(n, dtype=bool)
    for i, h in enumerate(h_positions):
        d_centre = np.linalg.norm(h - cluster_centre)
        if d_centre < min_outside_distance:
            mask[i] = False
            continue
        # Distance to nearest backbone atom
        d_nearest = np.min(np.linalg.norm(backbone_positions - h, axis=1))
        # Real surface H: d_nearest ~ 1.5-2.0 Å, much smaller than d_centre
        # Endohedral H: d_nearest ~ 2.5+ Å, comparable to d_centre
        if d_nearest > d_centre - 0.5:
            mask[i] = False
    return mask


def main():
    cfg = load_config()
    setup_logging(cfg["io"]["log_level"])

    res = Path(cfg["io"]["results_dir"])
    minima_dir = res / "minima"
    out_dir = ensure_dir(res / "orbits")
    rep_dir = ensure_dir(out_dir / "representatives")

    summary = load_json(minima_dir / "summary.json")
    minima = summary["minima"]
    n = len(minima)
    log.info("Loaded %d minima", n)

    energies = np.array([m["energy_eV"] for m in minima])
    h_positions = np.array([m["h_position_cluster_frame"] for m in minima])

    # Reference cluster geometry for "outside" filter
    ref = read(minima_dir / "reference_bare.xyz")
    centre = ref.get_positions().mean(axis=0)
    backbone_pos = ref.get_positions()

    # Filter endohedral / artefact sites.
    # Primary: ConvexHull test (geometrically exact — H inside Mo+S hull = drop).
    # Fallback to the old sphere heuristic if scipy is not available.
    try:
        from utils.symmetry import build_hull, is_inside_hull
        hull = build_hull(ref)
        keep_mask = np.array(
            [not is_inside_hull(h, hull, margin=0.0) for h in h_positions]
        )
        log.info("Using ConvexHull endohedral filter")
    except Exception as e:
        log.warning("ConvexHull filter unavailable (%s) — falling back to "
                    "sphere distance heuristic", e)
        min_dist = cfg["orbits"].get("min_distance_from_centre", 2.5)
        keep_mask = filter_endohedral_sites(
            h_positions, centre, backbone_pos, min_dist,
        )

    n_dropped = int((~keep_mask).sum())
    if n_dropped:
        log.info("Filtered %d endohedral/artefact sites:", n_dropped)
        for i in np.where(~keep_mask)[0]:
            log.info("  site %d: ΔE=%.3f, |H-centre|=%.2f Å",
                     minima[i]["site_id"],
                     minima[i]["delta_E_from_lowest_eV"],
                     float(np.linalg.norm(h_positions[i] - centre)))

    surface_idx = np.where(keep_mask)[0]
    surface_energies = energies[keep_mask]

    # Group by energy
    e_tol = cfg["orbits"]["energy_tol_eV"]
    groups_local = group_by_energy(surface_energies, e_tol)
    # map back to global site indices
    groups = [[int(surface_idx[k]) for k in grp] for grp in groups_local]

    log.info("Identified %d site types from %d surface minima:",
             len(groups), len(surface_idx))

    types = []
    for type_id, members in enumerate(groups):
        rep_idx = members[0]   # all have ~identical energy, take first
        rep_minimum = minima[rep_idx]

        # Load representative geometry from disk
        site_xyz = minima_dir / f"site_{rep_idx:02d}.xyz"
        if site_xyz.is_file():
            atoms = read(site_xyz)
        else:
            log.warning("Missing %s, skipping representative dump", site_xyz)
            atoms = None

        type_info = {
            "type_id": type_id,
            "type_label": chr(ord("A") + type_id) if type_id < 26
                          else f"T{type_id}",
            "representative_site_id": rep_idx,
            "energy_eV": float(rep_minimum["energy_eV"]),
            "delta_E_from_lowest_eV": float(
                rep_minimum["delta_E_from_lowest_eV"]
            ),
            "multiplicity": len(members),
            "member_site_ids": members,
            "h_position_representative": rep_minimum["h_position_cluster_frame"],
        }
        types.append(type_info)

        if atoms is not None:
            write(rep_dir / f"site_type_{type_id:02d}.xyz", atoms)

        log.info("  type %s: %2d members, ΔE = %.4f eV, "
                 "rep = site_%02d",
                 type_info["type_label"],
                 len(members),
                 type_info["delta_E_from_lowest_eV"],
                 rep_idx)

    output = {
        "n_types": len(types),
        "n_surface_minima": int(len(surface_idx)),
        "n_dropped_endohedral": n_dropped,
        "energy_tol_eV": e_tol,
        "types": types,
    }
    dump_json(output, out_dir / "types.json")
    log.info("Wrote %s", out_dir / "types.json")


if __name__ == "__main__":
    main()
