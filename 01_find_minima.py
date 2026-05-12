#!/usr/bin/env python3
"""
Step 1: Find inequivalent H@cluster minima.

  - Load relaxed bare cluster.
  - Generate candidate H starting positions (above each S, above each Mo,
    above S-S and Mo-Mo bridge midpoints).
  - For each start: build cluster+H, NEP-relax with FixCom (no drift).
  - Deduplicate by (energy bin, H position in cluster frame after Kabsch).

Output:
  results/minima/site_<k>.xyz       (k = 0 .. N_sites-1)
  results/minima/all_starts.xyz     (debug: all relaxed starts)
  results/minima/summary.json       (energies, multiplicities, descriptors)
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

# Local imports
sys.path.insert(0, str(Path(__file__).parent))
from nep_calculator import attach_calculator
from utils.io_helpers import setup_logging, load_config, dump_json, ensure_dir
from utils.deduplicate import deduplicate_minima
from utils.alignment import h_position_in_cluster_frame

log = logging.getLogger("find_minima")


# ---------------------------------------------------------------------------
#  Geometry preparation
# ---------------------------------------------------------------------------
def prepare_cluster(cluster_file: str, vacuum: float) -> Atoms:
    """Load cluster, centre it in a cubic box with given vacuum padding."""
    atoms = read(cluster_file)
    atoms.center(vacuum=vacuum)
    # NEP requires a cell; PBC=True with large vacuum is the standard trick
    # for isolated systems.
    atoms.pbc = True
    return atoms


def relax_bare_cluster(atoms: Atoms, potential_file: str, device: str,
                       fmax: float, max_steps: int) -> Atoms:
    """Relax the bare cluster in NEP. This is our reference geometry."""
    atoms = atoms.copy()
    attach_calculator(atoms, potential_file, device)
    atoms.set_constraint(FixCom())
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=max_steps)
    atoms.set_constraint()  # remove constraint for downstream cleanliness
    e = atoms.get_potential_energy()
    log.info("Bare cluster relaxed: E = %.6f eV (fmax goal %.3f)", e, fmax)
    return atoms


# ---------------------------------------------------------------------------
#  H starting position grid
# ---------------------------------------------------------------------------
def _fibonacci_sphere(n: int) -> np.ndarray:
    """Return n approximately uniformly distributed unit vectors on S^2."""
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    idx = np.arange(n)
    theta = np.arccos(1.0 - 2.0 * (idx + 0.5) / n)
    phi = 2.0 * np.pi * idx / golden
    return np.column_stack([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta),
    ])


def generate_h_starts(cluster: Atoms, cfg: dict) -> np.ndarray:
    """
    Generate candidate H starting positions.

    Strategy:
      1. Single-outward point above each atom (original behaviour).
      2. Fibonacci-sphere sampling around each atom: N directions uniformly
         distributed on a sphere of radius h_above_atom, filtered by the
         cluster ConvexHull (keeps only positions outside the cluster).
         This catches all binding modes, including tilted S–H sites that
         the outward-direction pass misses.
      3. Bridge midpoints (any pair within bridge_cutoff), offset outward.

    Deduplication of starting positions (0.3 Å tolerance) prevents
    equivalent starts from being relaxed multiple times.
    """
    from utils.symmetry import build_hull, is_inside_hull

    pos = cluster.get_positions()
    syms = np.array(cluster.get_chemical_symbols())
    com = pos.mean(axis=0)
    hull = build_hull(cluster)

    d_per_elem = cfg["minima_search"].get("h_above_atom", {}) or {}
    d_default = cfg["minima_search"]["h_above_default"]
    n_sphere = int(cfg["minima_search"].get("sphere_n_angles", 12))
    directions = _fibonacci_sphere(n_sphere)

    seen: list[np.ndarray] = []
    starts: list[np.ndarray] = []
    POS_TOL = 0.3  # Å — dedup tolerance for starting positions

    def add(h: np.ndarray):
        if is_inside_hull(h, hull, margin=0.5):
            return
        if any(np.linalg.norm(h - s) < POS_TOL for s in seen):
            return
        seen.append(h.copy())
        starts.append(h.copy())

    def outward(point):
        v = point - com
        nv = np.linalg.norm(v)
        return v / nv if nv > 1e-6 else np.array([0.0, 0.0, 1.0])

    n_atoms = len(cluster)

    # 1) Single outward point above each atom
    for i in range(n_atoms):
        d = float(d_per_elem.get(syms[i], d_default))
        add(pos[i] + d * outward(pos[i]))

    # 2) Fibonacci sphere around each atom
    for i in range(n_atoms):
        d = float(d_per_elem.get(syms[i], d_default))
        for dv in directions:
            add(pos[i] + d * dv)

    # 3) Bridge midpoints
    cutoff = cfg["minima_search"]["bridge_cutoff"]
    d_br = cfg["minima_search"]["h_above_bridge"]
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            if np.linalg.norm(pos[i] - pos[j]) < cutoff:
                mid = 0.5 * (pos[i] + pos[j])
                add(mid + d_br * outward(mid))

    starts_arr = np.array(starts)
    log.info(
        "Generated %d candidate H starts "
        "(outward + sphere N=%d + bridges; ConvexHull-filtered)",
        len(starts_arr), n_sphere,
    )
    return starts_arr


def relax_one_start(reference_cluster: Atoms, h_pos: np.ndarray,
                    potential_file: str, device: str,
                    fmax: float, max_steps: int):
    """
    Build cluster + H at h_pos, relax with FixCom, return (atoms, energy, ok).
    """
    atoms = reference_cluster.copy()
    atoms.append("H")
    pos = atoms.get_positions()
    pos[-1] = h_pos
    atoms.set_positions(pos)

    attach_calculator(atoms, potential_file, device)
    atoms.set_constraint(FixCom())
    opt = BFGS(atoms, logfile=None)
    try:
        converged = opt.run(fmax=fmax, steps=max_steps)
        e = atoms.get_potential_energy()
        atoms.set_constraint()
        return atoms, float(e), bool(converged)
    except Exception as exc:
        log.warning("Relaxation failed for start at %s: %s", h_pos, exc)
        return None, None, False


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------
def main():
    cfg = load_config()
    setup_logging(cfg["io"]["log_level"])

    out_dir = ensure_dir(Path(cfg["io"]["results_dir"]) / "minima")

    # Step 1.1: relax bare cluster as reference frame
    log.info("Step 1.1: relaxing bare cluster")
    raw = prepare_cluster(cfg["geometry"]["cluster_file"],
                          cfg["geometry"]["vacuum"])
    reference = relax_bare_cluster(
        raw,
        cfg["nep"]["potential_file"], cfg["nep"]["device"],
        cfg["minima_search"]["fmax"], cfg["minima_search"]["max_steps"],
    )
    write(out_dir / "reference_bare.xyz", reference)
    e_bare = reference.get_potential_energy()

    # Step 1.2: generate trial H positions
    log.info("Step 1.2: generating H starting grid")
    starts = generate_h_starts(reference, cfg)

    # Step 1.3: relax each
    log.info("Step 1.3: relaxing %d (cluster + H) configurations", len(starts))
    relaxed: list[Atoms] = []
    energies: list[float] = []
    failed = 0

    for k, h_pos in enumerate(starts):
        atoms, e, ok = relax_one_start(
            reference, h_pos,
            cfg["nep"]["potential_file"], cfg["nep"]["device"],
            cfg["minima_search"]["fmax"], cfg["minima_search"]["max_steps"],
        )
        if not ok or atoms is None:
            failed += 1
            continue
        relaxed.append(atoms)
        energies.append(e)
        if (k + 1) % 10 == 0:
            log.info("  %d / %d starts done", k + 1, len(starts))

    log.info("Relaxed %d / %d starts (%d failed/unconverged)",
             len(relaxed), len(starts), failed)

    # Filter out non-binding minima: any relaxed structure with E above
    # E_bare + E_H_atom (i.e. not actually adsorbed) is not a useful site.
    # We don't have an absolute reference for E_H, so use a relative filter:
    # drop anything more than `binding_filter_eV` above the global minimum.
    binding_filter = cfg["minima_search"].get("binding_filter_eV", 1.5)
    if relaxed:
        e_min = min(energies)
        keep = [(a, e) for a, e in zip(relaxed, energies)
                if e - e_min < binding_filter]
        n_dropped = len(relaxed) - len(keep)
        if n_dropped:
            log.info("Filtered out %d high-energy non-binding configs "
                     "(>%g eV above global min)", n_dropped, binding_filter)
        relaxed = [a for a, _ in keep]
        energies = [e for _, e in keep]

    # Save raw trajectory of all relaxed starts (debug aid)
    if relaxed:
        write(out_dir / "all_starts.xyz", relaxed)

    # Step 1.4: deduplicate
    log.info("Step 1.4: deduplicating minima")
    records = deduplicate_minima(
        relaxed, energies, reference,
        e_tol=cfg["minima_search"]["dedup_E_tol"],
        rmsd_tol=cfg["minima_search"]["dedup_rmsd_tol"],
    )
    log.info("Found %d inequivalent minima", len(records))

    # Step 1.5: write outputs
    summary = {
        "n_starts_generated": int(len(starts)),
        "n_relaxed_ok": int(len(relaxed)),
        "n_failed": int(failed),
        "n_inequivalent_minima": len(records),
        "E_bare_cluster_eV": float(e_bare),
        "minima": [],
    }
    for k, rec in enumerate(records):
        write(out_dir / f"site_{k:02d}.xyz", rec.atoms)
        # adsorption energy (cluster + H) - cluster - reference H not included;
        # we just store total NEP energy here. ZPE/H-reference handled in your
        # microkinetic model upstream.
        summary["minima"].append({
            "site_id": k,
            "energy_eV": rec.energy,
            "delta_E_from_lowest_eV": float(rec.energy - records[0].energy),
            "h_position_cluster_frame": rec.h_position.tolist(),
            "multiplicity": rec.multiplicity,
            "members": rec.members,
        })

    dump_json(summary, out_dir / "summary.json")
    log.info("Wrote %s", out_dir / "summary.json")
    log.info("Done. Lowest E = %.4f eV, highest minimum +%.4f eV above",
             records[0].energy,
             records[-1].energy - records[0].energy if len(records) > 1 else 0.0)


if __name__ == "__main__":
    main()
