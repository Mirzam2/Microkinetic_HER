#!/usr/bin/env python3
"""
Step 075: Relax H2* on each site type representative.

For each type from results/elementary/all_types.json, place an H2 molecule
above the anchor atom of the representative geometry and relax with the NEP
potential. Writes per-type dG_ads_H2 to results/h2_minima/summary.json.

Idempotent: skip if summary.json exists (use --force to rerun).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from utils.io_helpers import setup_logging, load_config, dump_json, ensure_dir, load_json
from utils.microkinetics import compute_h2_gas_reference

log = logging.getLogger("075_h2_minima")


def _find_representative(type_entry: dict, base_dir: Path) -> Path | None:
    """Source priority for type representative xyz file."""
    label = type_entry.get("type_label", "")
    tid   = type_entry.get("type_id", "")

    candidates = [
        base_dir / "elementary" / "representatives" / f"type_{label}.xyz",
        base_dir / "orbits"     / "representatives" / f"site_type_{tid:02d}.xyz"
        if isinstance(tid, int) else None,
        base_dir / "orbits"     / "representatives" / f"site_type_0{tid}.xyz",
    ]
    rep_sid = type_entry.get("representative_site_id")
    if rep_sid is not None:
        candidates.append(base_dir / "minima" / f"site_{int(rep_sid):02d}.xyz")

    for p in candidates:
        if p and Path(p).is_file():
            return Path(p)
    return None


def _load_xyz_ase(path: Path):
    """Load first frame from xyz file, return ASE Atoms."""
    from ase.io import read
    return read(str(path), index=0)


def _backbone_symbols(atoms):
    """Return boolean mask: True for Mo or S atoms."""
    syms = np.array(atoms.get_chemical_symbols())
    return (syms == "Mo") | (syms == "S")


def _find_anchor(atoms, h_idx: int, max_dist: float) -> int | None:
    """Return index of closest Mo/S atom to H within max_dist Å."""
    pos = atoms.positions
    hp  = pos[h_idx]
    mask = _backbone_symbols(atoms)
    dists = np.linalg.norm(pos[mask] - hp, axis=1)
    backbone_indices = np.where(mask)[0]
    if len(dists) == 0:
        return None
    closest = backbone_indices[np.argmin(dists)]
    if dists.min() > max_dist:
        return None
    return int(closest)


def _place_h2(atoms, anchor_idx: int, h_above: float,
              bond_AA: float, tilt_deg: float):
    """
    Return Atoms with H2 placed above anchor_idx atom.

    The H2 axis is tilted tilt_deg from the surface normal to break degeneracy.
    """
    from ase import Atoms

    anchor_pos = atoms.positions[anchor_idx]
    # outward normal: vector from cluster COM to anchor
    com = atoms.positions[_backbone_symbols(atoms)].mean(axis=0)
    normal = anchor_pos - com
    norm = np.linalg.norm(normal)
    if norm < 1e-6:
        normal = np.array([0.0, 0.0, 1.0])
    else:
        normal /= norm

    # tilt axis perpendicular to normal
    perp = np.cross(normal, np.array([1.0, 0.0, 0.0]))
    if np.linalg.norm(perp) < 1e-6:
        perp = np.cross(normal, np.array([0.0, 1.0, 0.0]))
    perp /= np.linalg.norm(perp)

    theta = math.radians(tilt_deg)
    axis  = math.cos(theta) * normal + math.sin(theta) * perp

    # centre of H2 above anchor
    h2_centre = anchor_pos + normal * h_above

    h1_pos = h2_centre + axis * (bond_AA / 2)
    h2_pos = h2_centre - axis * (bond_AA / 2)

    new_atoms = atoms.copy()
    # append two H atoms
    from ase import Atoms as AseAtoms
    h2mol = AseAtoms("H2", positions=[h1_pos, h2_pos])
    new_atoms += h2mol
    return new_atoms


def _h_desorbed(atoms, max_h_backbone_dist: float) -> bool:
    """True if either H (last two atoms) is too far from all Mo/S."""
    pos  = atoms.positions
    mask = _backbone_symbols(atoms)
    bb   = pos[mask]
    for hi in [-1, -2]:
        dists = np.linalg.norm(bb - pos[hi], axis=1)
        if dists.min() > max_h_backbone_dist:
            return True
    return False


def _h2_dissociated(atoms, max_hh: float) -> bool:
    """True if H-H distance of last two atoms exceeds max_hh."""
    d = np.linalg.norm(atoms.positions[-1] - atoms.positions[-2])
    return float(d) > max_hh


def relax_h2_on_type(type_entry: dict, base_dir: Path, h2_gas_energy: float,
                     E_bare: float, cfg: dict) -> dict:
    """
    Relax H2* on one type representative. Returns result dict.
    """
    from ase.optimize import BFGS
    from ase.constraints import FixCom

    h2cfg  = cfg["h2_minima"]
    nepcfg = cfg["nep"]
    label  = type_entry.get("type_label", str(type_entry.get("type_id")))

    from nep_calculator import make_calculator

    xyz_path = _find_representative(type_entry, base_dir)
    if xyz_path is None:
        log.warning("type %s: no representative xyz found, skipping", label)
        return {"type_id": type_entry["type_id"], "type_label": label,
                "flags": ["REP_NOT_FOUND"]}

    atoms = _load_xyz_ase(xyz_path)
    syms  = atoms.get_chemical_symbols()

    # find H atom index in representative (last H or only H)
    h_indices = [i for i, s in enumerate(syms) if s == "H"]
    if len(h_indices) != 1:
        log.warning("type %s: expected 1 H in representative, found %d",
                    label, len(h_indices))
        return {"type_id": type_entry["type_id"], "type_label": label,
                "flags": ["REP_H_COUNT_ERROR"]}
    h_idx = h_indices[0]

    anchor_max = float(h2cfg.get("anchor_max_dist_AA", 2.0))
    anchor_idx = _find_anchor(atoms, h_idx, anchor_max)
    if anchor_idx is None:
        log.warning("type %s: no backbone atom within %.1f Å of H", label, anchor_max)
        return {"type_id": type_entry["type_id"], "type_label": label,
                "flags": ["ANCHOR_NOT_FOUND"]}

    anchor_sym = syms[anchor_idx]
    h_above_map = h2cfg.get("h2_above_atom", {})
    h_above = float(h_above_map.get(anchor_sym,
                                    h2cfg.get("h2_above_default", 1.8)))
    bond_AA  = float(h2cfg.get("h2_bond_AA", 0.74))
    tilt_deg = float(h2cfg.get("h2_tilt_deg", 30.0))

    # build cluster + H2 start config (cluster has 1 H from representative
    # — we want cluster BARE + H2, so remove the original H first)
    bare_atoms = atoms[[i for i in range(len(atoms)) if i != h_idx]]
    start = _place_h2(bare_atoms, anchor_idx if anchor_idx < h_idx else anchor_idx - 1,
                      h_above, bond_AA, tilt_deg)

    start.calc = make_calculator(nepcfg["potential_file"], nepcfg["device"])
    start.set_constraint(FixCom())

    opt = BFGS(start, logfile=None)
    opt.run(fmax=float(h2cfg.get("fmax", 0.01)),
            steps=int(h2cfg.get("max_steps", 500)))

    flags = []
    if _h2_dissociated(start, float(h2cfg.get("max_hh_dist_AA", 1.5))):
        flags.append("H2_DISSOCIATED")
        log.warning("type %s: H2 dissociated during relaxation", label)
    if _h_desorbed(start, float(h2cfg.get("max_h_backbone_dist_AA", 3.5))):
        flags.append("H2_DESORBED_DURING_RELAX")
        log.warning("type %s: H2 desorbed from cluster during relaxation", label)

    E_cluster_h2 = float(start.get_potential_energy())
    r_HH = float(np.linalg.norm(start.positions[-1] - start.positions[-2]))

    cor_H2 = cfg.get("microkinetics", {}).get("corrections", {}).get("corr_H2_eV", 0.10)
    dG_ads_H2 = E_cluster_h2 - E_bare - h2_gas_energy + float(cor_H2)

    h2_pos_cluster = start.positions[-2:].mean(axis=0).tolist()

    return {
        "type_id":            int(type_entry["type_id"]),
        "type_label":         label,
        "anchor_element":     anchor_sym,
        "E_cluster_H2_eV":   E_cluster_h2,
        "dG_ads_H2_eV":      dG_ads_H2,
        "r_HH_AA":           r_HH,
        "h2_position_cluster_frame": h2_pos_cluster,
        "flags":             flags,
    }


def main():
    parser = argparse.ArgumentParser(description="Step 075: H2* minima per type")
    parser.add_argument("--force", action="store_true",
                        help="Rerun even if summary.json exists")
    args = parser.parse_args()

    cfg      = load_config()
    setup_logging(cfg["io"]["log_level"])
    base_dir = Path(cfg["io"]["results_dir"])
    out_dir  = ensure_dir(base_dir / "h2_minima")
    summary_path = out_dir / "summary.json"

    if summary_path.is_file() and not args.force:
        log.info("summary.json exists — skipping (use --force to rerun)")
        return

    # load types
    types_path = base_dir / "elementary" / "all_types.json"
    if not types_path.is_file():
        log.error("all_types.json not found at %s — run steps 01–035 first", types_path)
        sys.exit(1)
    all_types_data = load_json(types_path)
    types = all_types_data.get("types", [])

    # load E_bare
    minima_summary = load_json(base_dir / "minima" / "summary.json")
    E_bare = float(minima_summary.get("E_bare_cluster_eV", 0.0))

    # H2 gas reference
    h2_cache = out_dir / "h2_gas.json"
    h2_gas_energy = float(compute_h2_gas_reference(
        cfg["nep"]["potential_file"],
        cfg["nep"]["device"],
        h2_cache,
    )["E_h2_gas_eV"])

    log.info("Processing %d types...", len(types))
    results = []
    for t in types:
        label = t.get("type_label", str(t.get("type_id")))
        xyz_out = out_dir / f"type_{label}_h2.xyz"

        # idempotent: reuse existing xyz if present and not forced
        if xyz_out.is_file() and not args.force:
            log.info("type %s: xyz exists, loading cached result", label)
            # rebuild result from existing data if in summary
            results.append({"type_id": t["type_id"], "type_label": label,
                            "_cached": True})
            continue

        log.info("type %s: relaxing H2*...", label)
        result = relax_h2_on_type(t, base_dir, h2_gas_energy, E_bare, cfg)
        results.append(result)

        # save xyz (skip if flags indicate failure)
        if not result.get("flags"):
            from ase.io import read as ase_read, write as ase_write
            rep_path = _find_representative(t, base_dir)
            if rep_path:
                atoms = _load_xyz_ase(rep_path)
                syms  = atoms.get_chemical_symbols()
                h_indices = [i for i, s in enumerate(syms) if s == "H"]
                if len(h_indices) == 1:
                    h_idx = h_indices[0]
                    anchor_max = float(cfg["h2_minima"].get("anchor_max_dist_AA", 2.0))
                    anchor_idx = _find_anchor(atoms, h_idx, anchor_max)
                    if anchor_idx is not None:
                        anchor_sym = syms[anchor_idx]
                        h2cfg = cfg["h2_minima"]
                        h_above_map = h2cfg.get("h2_above_atom", {})
                        h_above = float(h_above_map.get(anchor_sym,
                                        h2cfg.get("h2_above_default", 1.8)))
                        bare_atoms = atoms[[i for i in range(len(atoms)) if i != h_idx]]
                        ai = anchor_idx if anchor_idx < h_idx else anchor_idx - 1
                        start = _place_h2(bare_atoms, ai,
                                          h_above,
                                          float(h2cfg.get("h2_bond_AA", 0.74)),
                                          float(h2cfg.get("h2_tilt_deg", 30.0)))
                        from nep_calculator import make_calculator
                        from ase.optimize import BFGS
                        from ase.constraints import FixCom
                        start.calc = make_calculator(
                            cfg["nep"]["potential_file"], cfg["nep"]["device"])
                        start.set_constraint(FixCom())
                        opt = BFGS(start, logfile=None)
                        opt.run(fmax=float(h2cfg.get("fmax", 0.01)),
                                steps=int(h2cfg.get("max_steps", 500)))
                        ase_write(str(xyz_out), start)

        log.info("type %s: dG_ads_H2 = %.4f eV  flags=%s",
                 label,
                 result.get("dG_ads_H2_eV", float("nan")),
                 result.get("flags", []))

    # write summary (exclude _cached placeholders)
    clean_results = [r for r in results if not r.get("_cached")]
    dump_json(clean_results, summary_path)
    log.info("Wrote %s  (%d entries)", summary_path, len(clean_results))

    accepted = [r for r in clean_results if not r.get("flags")]
    log.info("Accepted %d / %d types (no flags)", len(accepted), len(clean_results))
    for r in clean_results:
        tag = "OK" if not r.get("flags") else ",".join(r["flags"])
        log.info("  type %-4s  dG_H2 = %+.4f eV  [%s]",
                 r.get("type_label", "?"),
                 r.get("dG_ads_H2_eV", float("nan")),
                 tag)


if __name__ == "__main__":
    main()
