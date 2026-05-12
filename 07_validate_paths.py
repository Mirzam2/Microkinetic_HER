#!/usr/bin/env python3
"""
Step 7 (optional): Structural validation of accepted NEB paths.

For each accepted transition (nu0 != null) in results/vibs/summary.json:
  - Load path.xyz from results/elementary_neb/{segment_id}/
  - Kabsch-align backbone (Mo+S) of each image vs image 0
  - Report max backbone RMSD, H displacement, imag freq, saddle index

Flags:
  BACKBONE_DISTORTED       backbone_rmsd_max > 0.30 A  (cluster moved)
  H_LARGE_DISPLACEMENT     H end-to-end displacement > 5.0 A
  ASYMMETRIC_INTRATYPE     |Ea_fwd - Ea_bwd| > 10 meV for alpha==beta hop

Output:
  results/report/validation_report.csv
  stdout: formatted table
"""
from __future__ import annotations
import csv, logging, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from utils.io_helpers import setup_logging, load_config, load_json
from utils.alignment import backbone_rmsd as _backbone_rmsd

try:
    from ase.io import iread as ase_iread
except ImportError:
    print("ASE required: pip install ase --break-system-packages")
    sys.exit(1)

log = logging.getLogger("validate")

BACKBONE_RMSD_THRESH = 0.30   # Å
H_DISP_THRESH        = 5.00   # Å
ASYM_EA_THRESH       = 0.010  # eV


def _load_profile_energies(neb_dir: Path, seg_id: str) -> list[float]:
    """Read deltaE_eV column from profile.csv; empty list on failure."""
    p = neb_dir / seg_id / "profile.csv"
    if not p.is_file():
        return []
    try:
        vals = []
        with open(p) as f:
            reader = csv.DictReader(f)
            for row in reader:
                vals.append(float(row["deltaE_eV"]))
        return vals
    except Exception:
        return []


def validate_path(seg_id: str, neb_dir: Path) -> dict:
    path_xyz = neb_dir / seg_id / "path.xyz"
    result: dict = {
        "backbone_rmsd_max_A": None,
        "h_disp_start_end_A": None,
        "saddle_image_idx": None,
        "flags": [],
    }

    if not path_xyz.is_file():
        result["flags"].append("PATH_XYZ_MISSING")
        return result

    try:
        frames = list(ase_iread(str(path_xyz)))
    except Exception as e:
        result["flags"].append(f"READ_ERROR")
        log.warning("%s: %s", seg_id, e)
        return result

    if len(frames) < 3:
        result["flags"].append("TOO_FEW_IMAGES")
        return result

    ref = frames[0]

    # Backbone RMSD of each image vs image 0
    rmsds = []
    for atoms in frames[1:]:
        try:
            rmsds.append(_backbone_rmsd(atoms, ref))
        except Exception:
            rmsds.append(0.0)

    rmsd_max = float(np.max(rmsds))
    result["backbone_rmsd_max_A"] = round(rmsd_max, 4)
    if rmsd_max > BACKBONE_RMSD_THRESH:
        result["flags"].append("BACKBONE_DISTORTED")

    # H displacement start → end (H is the last atom in all path frames)
    try:
        h_start = frames[0].get_positions()[-1]
        h_end   = frames[-1].get_positions()[-1]
        h_disp  = float(np.linalg.norm(h_end - h_start))
        result["h_disp_start_end_A"] = round(h_disp, 3)
        if h_disp > H_DISP_THRESH:
            result["flags"].append("H_LARGE_DISPLACEMENT")
    except Exception:
        pass

    # Saddle index from profile.csv (image with max deltaE)
    de = _load_profile_energies(neb_dir, seg_id)
    if de:
        result["saddle_image_idx"] = int(np.argmax(de))

    return result


def main():
    cfg = load_config()
    setup_logging(cfg['io']['log_level'])
    res     = Path(cfg['io']['results_dir'])
    vibs_f  = res / 'vibs' / 'summary.json'
    neb_dir = res / 'elementary_neb'
    out_dir = res / 'report'
    out_dir.mkdir(parents=True, exist_ok=True)

    if not vibs_f.is_file():
        log.error("results/vibs/summary.json not found — run step 4 first")
        sys.exit(1)

    vibs = load_json(vibs_f)
    accepted = [tr for tr in vibs.get('transitions', [])
                if tr.get('nu0_fwd_invs') is not None]
    log.info("Validating %d accepted transitions", len(accepted))

    rows = []
    for tr in accepted:
        seg_id  = tr['segment_id']
        metrics = validate_path(seg_id, neb_dir)

        flags = list(metrics['flags'])
        if tr.get('type_alpha') == tr.get('type_beta'):
            delta_ea = abs(tr['Ea_fwd_eV'] - tr['Ea_bwd_eV'])
            if delta_ea > ASYM_EA_THRESH:
                flags.append(f"ASYMMETRIC_INTRATYPE(d={delta_ea:.4f}eV)")

        rows.append({
            "segment_id":          seg_id,
            "type_alpha":          tr.get('type_alpha', '?'),
            "type_beta":           tr.get('type_beta',  '?'),
            "Ea_fwd_eV":           f"{tr['Ea_fwd_eV']:.4f}",
            "Ea_bwd_eV":           f"{tr['Ea_bwd_eV']:.4f}",
            "imag_freq_cm":        f"{tr.get('imag_freq_at_saddle_cm') or 0.0:.1f}",
            "backbone_rmsd_max_A": metrics.get('backbone_rmsd_max_A', 'N/A'),
            "h_disp_A":            metrics.get('h_disp_start_end_A',  'N/A'),
            "saddle_idx":          metrics.get('saddle_image_idx',     'N/A'),
            "flags":               ';'.join(flags) if flags else 'OK',
        })

    # ── Print table ────────────────────────────────────────────────────────────
    print_cols = ["segment_id", "Ea_fwd_eV", "imag_freq_cm",
                  "backbone_rmsd_max_A", "h_disp_A", "flags"]
    col_w = {c: max(len(c), max(len(str(r[c])) for r in rows))
             for c in print_cols}
    header = "  ".join(c.ljust(col_w[c]) for c in print_cols)
    sep    = "  ".join("-" * col_w[c] for c in print_cols)
    print("\n" + header)
    print(sep)
    n_flagged = 0
    for r in rows:
        line = "  ".join(str(r[c]).ljust(col_w[c]) for c in print_cols)
        print(line)
        if r['flags'] != 'OK':
            n_flagged += 1
    print(f"\n{len(rows)} transitions validated — {n_flagged} flagged.\n")

    # ── Write CSV ──────────────────────────────────────────────────────────────
    out_csv = out_dir / 'validation_report.csv'
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log.info("written: %s", out_csv)


if __name__ == '__main__':
    main()
