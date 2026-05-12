#!/usr/bin/env python3
"""
Step 2: Build the graph of candidate diffusion transitions BETWEEN TYPES.

For each pair of types (α, β), we want to find the geometrically nearest
pair of representative sites — one of type α, one of type β. NEB will
then run on this single representative pair, and by symmetry the result
applies to all symmetry-related pairs.

Special case for α == β (intra-orbit hops):
   We pick the two GEOMETRICALLY CLOSEST sites of the same type. These
   represent the "elementary" hop between two equivalent sites — physically
   important because long-range diffusion mostly proceeds through
   intra-orbit hops within the lowest-energy orbit (e.g. apical-to-apical).

We also classify each type-pair into geometric "transition classes":
for a given type-α site, the set of type-β neighbours within `pair_cutoff`
may fall into multiple distance buckets, each representing a distinct
elementary jump (e.g. cis vs. trans). A bucket of width `distance_bucket_AA`
separates them.

Output:
  results/graph/transitions.json
    - one entry per (type_α, type_β, transition_class) needing NEB
    - includes the multiplicity m_{αβc}: number of equivalent type-β
      neighbours of class c around one type-α representative
"""
from __future__ import annotations
import logging
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
from ase.io import read

sys.path.insert(0, str(Path(__file__).parent))
from utils.io_helpers import (
    setup_logging, load_config, dump_json, load_json, ensure_dir
)

log = logging.getLogger("graph")


def cluster_distances_into_buckets(
    distances: np.ndarray, bucket_width: float,
) -> list[list[int]]:
    """
    Sort distances ascending and group into buckets where consecutive
    distances differ by less than bucket_width. Returns list of index lists.
    """
    if len(distances) == 0:
        return []
    order = np.argsort(distances)
    buckets: list[list[int]] = []
    current = [int(order[0])]
    for k in order[1:]:
        if abs(distances[k] - distances[current[-1]]) < bucket_width:
            current.append(int(k))
        else:
            buckets.append(current)
            current = [int(k)]
    buckets.append(current)
    return buckets


def main():
    cfg = load_config()
    setup_logging(cfg["io"]["log_level"])

    res = Path(cfg["io"]["results_dir"])
    minima_dir = res / "minima"
    types_file = res / "orbits" / "types.json"
    out_dir = ensure_dir(res / "graph")

    if not types_file.is_file():
        log.error("Missing %s. Run 015_classify_sites.py first.", types_file)
        return

    types_data = load_json(types_file)
    types = types_data["types"]
    n_types = len(types)
    log.info("Loaded %d types", n_types)

    summary_min = load_json(minima_dir / "summary.json")
    all_minima = summary_min["minima"]
    h_positions = np.array([m["h_position_cluster_frame"]
                            for m in all_minima])

    cutoff = cfg["graph"]["pair_cutoff"]
    bucket = cfg["graph"]["distance_bucket_AA"]
    transitions = []

    for alpha in range(n_types):
        rep_alpha_id = types[alpha]["representative_site_id"]
        rep_alpha_pos = h_positions[rep_alpha_id]
        members_alpha = types[alpha]["member_site_ids"]

        for beta in range(alpha, n_types):
            members_beta = types[beta]["member_site_ids"]

            if alpha == beta:
                cand_ids = [m for m in members_beta if m != rep_alpha_id]
            else:
                cand_ids = list(members_beta)

            if not cand_ids:
                continue

            cand_pos = h_positions[cand_ids]
            cand_dist = np.linalg.norm(cand_pos - rep_alpha_pos, axis=1)

            within = cand_dist < cutoff
            if not within.any():
                continue
            kept_ids = [cand_ids[k] for k in range(len(cand_ids))
                        if within[k]]
            kept_dist = cand_dist[within]

            buckets = cluster_distances_into_buckets(kept_dist, bucket)
            for class_id, bucket_idx in enumerate(buckets):
                multiplicity = len(bucket_idx)
                nearest_local = bucket_idx[
                    int(np.argmin([kept_dist[k] for k in bucket_idx]))
                ]
                target_id = kept_ids[nearest_local]
                d = float(kept_dist[nearest_local])

                transitions.append({
                    "type_alpha": alpha,
                    "type_beta": beta,
                    "transition_class": class_id,
                    "label": (f"{types[alpha]['type_label']}_"
                              f"{types[beta]['type_label']}_c{class_id}"),
                    "multiplicity": multiplicity,
                    "rep_site_alpha": rep_alpha_id,
                    "rep_site_beta": target_id,
                    "d_HH_AA": d,
                })

    log.info("Generated %d unique transitions across %d type pairs",
             len(transitions),
             len({(t["type_alpha"], t["type_beta"]) for t in transitions}))

    by_pair: dict = defaultdict(list)
    for t in transitions:
        by_pair[(t["type_alpha"], t["type_beta"])].append(t)
    for (a, b), entries in sorted(by_pair.items()):
        log.info("  %s ↔ %s: %d transition class(es)",
                 types[a]["type_label"], types[b]["type_label"], len(entries))
        for t in entries:
            log.info("    class %d: d=%.2f Å, mult=%d, sites %d→%d",
                     t["transition_class"], t["d_HH_AA"],
                     t["multiplicity"],
                     t["rep_site_alpha"], t["rep_site_beta"])

    dump_json({
        "n_types": n_types,
        "cutoff_AA": cutoff,
        "distance_bucket_AA": bucket,
        "transitions": transitions,
    }, out_dir / "transitions.json")
    log.info("Wrote %s", out_dir / "transitions.json")


if __name__ == "__main__":
    main()
