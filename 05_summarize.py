#!/usr/bin/env python3
"""
Step 5: Aggregate results across types, compute Boltzmann-averaged
diffusion rate, compare with HER turnover.

Key formula (type-resolved kMC):

  Population of type α:
      p_α(T) = m_α exp(-ΔE_α / kT) / Z
      (m_α = orbit multiplicity = number of physically equivalent sites
       belonging to this type)

  Total outflow rate from one site of type α:
      k_out(α; T) = Σ_{β,c} m_{αβc} · k(α→β,c; T)
      (m_{αβc} = number of equivalent type-β neighbours through transition
       class c around one type-α site)

  Macroscopic diffusion rate (averaged over thermal distribution of sites):
      <k_hop>(T) = Σ_α p_α(T) k_out(α; T)

This is the rate at which a single H atom hops anywhere on the cluster
surface, per unit time. Compare directly with k_HER (per-site turnover
from your microkinetic model).

Outputs:
  results/report/final_table.csv
  results/report/final_summary.json
  results/report/transition_matrix.csv
  results/report/arrhenius.png
"""
from __future__ import annotations
import logging
from pathlib import Path
import sys

import numpy as np
from ase import units

sys.path.insert(0, str(Path(__file__).parent))
from utils.io_helpers import (
    setup_logging, load_config, dump_json, load_json, ensure_dir
)
from utils.plotting import plot_neb_profiles, plot_arrhenius

log = logging.getLogger("summarize")


def _get_T(d: dict, T):
    """JSON round-trips int keys to strings; this fetches either."""
    return d.get(T, d.get(str(T)))


def compute_per_type_outflow(
    transitions: list[dict], n_types: int, T: float,
) -> tuple[np.ndarray, int]:
    """
    Sum k * multiplicity over all (forward and backward) transitions
    that originate at each type.

    For α == β (intra-type) we add only the forward contribution: the
    "backward" of an intra-type hop is the same physical channel viewed
    from the other end.
    """
    outflow = np.zeros(n_types)
    n_used = 0
    for t in transitions:
        if t.get("nu0_fwd_invs") is None:
            continue
        a = t["type_alpha"]
        b = t["type_beta"]
        m = t.get("multiplicity") or 1
        kf = _get_T(t["k_fwd_per_T"], T)
        kb = _get_T(t["k_bwd_per_T"], T)
        if kf is None or kb is None:
            continue

        if a == b:
            outflow[a] += m * kf
        else:
            outflow[a] += m * kf
            outflow[b] += m * kb
        n_used += 1
    return outflow, n_used


def compute_population(types: list[dict], T: float) -> np.ndarray:
    energies = np.array([t["energy_eV"] for t in types])
    mult = np.array([t.get("multiplicity") or 1 for t in types],
                    dtype=float)
    e0 = energies.min()
    kT = units.kB * T
    weights = mult * np.exp(-(energies - e0) / kT)
    Z = weights.sum()
    return weights / Z


def main():
    cfg = load_config()
    setup_logging(cfg["io"]["log_level"])

    res = Path(cfg["io"]["results_dir"])
    out_dir = ensure_dir(res / "report")

    types_file = res / "elementary" / "all_types.json"
    if not types_file.is_file():
        log.error("Missing %s. Run 035_decompose_paths.py first.", types_file)
        return

    types_data = load_json(types_file)
    types = types_data["types"]
    n_types = len(types)

    vib_summary = load_json(res / "vibs" / "summary.json")
    transitions = vib_summary.get("transitions", [])

    valid = [t for t in transitions if t.get("nu0_fwd_invs") is not None]
    if not valid:
        log.error("No valid transitions in vibs/summary.json — nothing to plot.")
        return

    # ------ Plots ------
    log.info("Plotting NEB profiles (elementary)")
    plot_neb_profiles(res / "elementary_neb", out_dir / "elementary_profiles.png")

    log.info("Plotting Arrhenius")
    plot_arrhenius(
        res / "vibs" / "rates.csv",
        cfg["analysis"]["temperatures"],
        out_dir / "arrhenius.png",
        k_HER=cfg["analysis"].get("k_HER_reference_invs"),
        k_HER_label=cfg["analysis"].get("k_HER_eta_label", ""),
    )

    # ------ Per-temperature aggregation ------
    Ts = cfg["analysis"]["temperatures"]
    table_lines = ["T_K,k_hop_avg_invs,Ea_min_eV,Ea_max_eV,"
                   "n_transitions_used,k_HER_ref_invs,ratio"]
    final = {"per_temperature": []}

    Eas = [t["Ea_fwd_eV"] for t in valid]
    Ea_min = float(np.min(Eas))
    Ea_max = float(np.max(Eas))

    log.info("=" * 70)
    log.info("PHASE 1 VERDICT")
    log.info("=" * 70)
    log.info("Site types:        %d", n_types)
    log.info("Valid transitions: %d / %d", len(valid), len(transitions))
    log.info("Forward barriers:  min %.3f eV, max %.3f eV", Ea_min, Ea_max)

    k_HER = float(cfg["analysis"].get("k_HER_reference_invs"))

    for T in Ts:
        outflow, n_used = compute_per_type_outflow(transitions, n_types, T)
        p = compute_population(types, T)
        k_avg = float(np.sum(p * outflow))

        ratio = (k_avg / k_HER) if k_HER else None
        ratio_str = f"{ratio:.4e}" if ratio is not None else ""
        table_lines.append(
            f"{T},{k_avg:.4e},{Ea_min:.4f},{Ea_max:.4f},"
            f"{n_used},{k_HER if k_HER else ''},{ratio_str}"
        )

        contrib = p * outflow
        dom_idx = int(np.argmax(contrib))

        final["per_temperature"].append({
            "T_K": T,
            "k_hop_avg_invs": k_avg,
            "n_transitions_used": n_used,
            "k_HER_ref_invs": k_HER,
            "ratio_hop_over_HER": ratio,
            "type_populations": p.tolist(),
            "type_outflows_invs": outflow.tolist(),
            "type_contributions_invs": contrib.tolist(),
            "dominant_type_id": dom_idx,
            "dominant_type_label": types[dom_idx].get("type_label"),
        })

        msg = (f"T={T} K  <k_hop>={k_avg:.2e} s⁻¹  "
               f"dominant: type {types[dom_idx].get('type_label')} "
               f"(contributes {contrib[dom_idx]:.2e})")
        if ratio is not None:
            msg += f"  k_hop/k_HER={ratio:.2e}"
        log.info(msg)

    log.info("=" * 70)

    # ------ Transition matrix ------
    matrix_lines = ["type_alpha,type_beta,multiplicity,Ea_fwd_eV,Ea_bwd_eV,"
                    "nu0_fwd_invs,nu0_bwd_invs"]
    for t in valid:
        matrix_lines.append(",".join([
            types[t["type_alpha"]].get("type_label", str(t["type_alpha"])),
            types[t["type_beta"]].get("type_label", str(t["type_beta"])),
            str(t.get("multiplicity", 1)),
            f"{t['Ea_fwd_eV']:.4f}",
            f"{t['Ea_bwd_eV']:.4f}",
            f"{t['nu0_fwd_invs']:.4e}",
            f"{t['nu0_bwd_invs']:.4e}",
        ]))
    (out_dir / "transition_matrix.csv").write_text("\n".join(matrix_lines))

    (out_dir / "final_table.csv").write_text("\n".join(table_lines))
    final["Ea_min_eV"] = Ea_min
    final["Ea_max_eV"] = Ea_max
    final["n_types"] = n_types
    final["n_transitions_total"] = len(transitions)
    final["n_transitions_valid"] = len(valid)
    final["k_HER_ref_invs"] = k_HER
    final["types"] = [
        {
            "type_id": t["type_id"],
            "type_label": t.get("type_label"),
            "energy_eV": t["energy_eV"],
            "delta_E_from_lowest_eV": t.get("delta_E_from_lowest_eV"),
            "multiplicity": t.get("multiplicity"),
        }
        for t in types
    ]
    dump_json(final, out_dir / "final_summary.json")

    log.info("All outputs in %s", out_dir)


if __name__ == "__main__":
    main()
