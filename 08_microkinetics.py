#!/usr/bin/env python3
"""
Step 08: Coupled diffusion + HER microkinetics.

Reads:
  results/elementary/all_types.json       (types with energies)
  results/graph/transitions.json          (m_abc per edge)
  results/vibs/summary.json               (hop rates at each T)
  results/minima/summary.json             (E_bare_cluster_eV)
  results/h2_minima/summary.json          (dG_ads_H2 per type, REQUIRED)

Writes to results/microkinetics/:
  j_vs_U.csv        -- U, J_total, J_V, J_H, J_T, J_des
  coverages.csv     -- U, theta_H_A, ..., theta_H2_A, ...
  tafel_metrics.json
  summary.json

Idempotent: skip if summary.json exists unless --force.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from utils.io_helpers import setup_logging, load_config, dump_json, ensure_dir, load_json
from utils.microkinetics import (
    MicrokineticsConfig,
    CoupledHERModel,
    compute_h2_gas_reference,
    compute_dG_ads_H,
    compute_dG_ads_H2,
    build_hop_table,
    tafel_metrics,
)

log = logging.getLogger("08_microkinetics")


_HC_EV_CM = 1.2399e-4  # h*c in eV·cm (for ZPE)


def _load_per_type_zpe(vibs_dir: Path, types: list[dict],
                       zero_threshold_cm: float = 10.0) -> dict[int, float]:
    """
    Load per-type ZPE from type_XX.npz Hessian files (written by step 04).
    Returns {type_id: ZPE_eV} for types where the .npz exists.
    ZPE = 0.5 * h*c * sum(real modes above zero_threshold_cm).
    """
    zpe: dict[int, float] = {}
    for t in types:
        tid = int(t["type_id"])
        path = vibs_dir / f"type_{tid:02d}.npz"
        if not path.is_file():
            log.warning("ZPE: type_%02d.npz not found, skipping", tid)
            continue
        data = np.load(path)
        freqs = data["freqs"]
        real_freqs = freqs[freqs > zero_threshold_cm]
        zpe[tid] = 0.5 * _HC_EV_CM * float(real_freqs.sum())
        log.debug("ZPE type %d: %.4f eV  (%d real modes)", tid, zpe[tid], len(real_freqs))
    return zpe


def _write_csv(path: Path, header: list[str], rows: list[list]):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Step 08: coupled microkinetics")
    parser.add_argument("--force", action="store_true",
                        help="Rerun even if summary.json exists")
    args = parser.parse_args()

    cfg      = load_config()
    setup_logging(cfg["io"]["log_level"])
    base_dir = Path(cfg["io"]["results_dir"])
    out_dir  = ensure_dir(base_dir / "microkinetics")
    summary_path = out_dir / "summary.json"

    if summary_path.is_file() and not args.force:
        log.info("summary.json exists — skipping (use --force to rerun)")
        return

    mk_cfg_raw = cfg.get("microkinetics", {})
    if not mk_cfg_raw.get("enabled", True):
        log.info("microkinetics.enabled = false, skipping")
        return

    # ── load pipeline outputs ──────────────────────────────────────────────────

    types_path = base_dir / "elementary" / "all_types.json"
    if not types_path.is_file():
        log.error("all_types.json not found — run steps 01–035 first")
        sys.exit(1)
    all_types_data = load_json(types_path)
    types = all_types_data.get("types", [])

    graph_path = base_dir / "graph" / "transitions.json"
    if not graph_path.is_file():
        log.error("graph/transitions.json not found — run step 02 first")
        sys.exit(1)
    transitions_graph = load_json(graph_path).get("transitions", [])

    vibs_path = base_dir / "vibs" / "summary.json"
    if not vibs_path.is_file():
        log.error("vibs/summary.json not found — run step 04 first")
        sys.exit(1)
    vibs_summary = load_json(vibs_path)

    minima_path = base_dir / "minima" / "summary.json"
    if not minima_path.is_file():
        log.error("minima/summary.json not found — run step 01 first")
        sys.exit(1)
    minima_summary = load_json(minima_path)
    E_bare = float(minima_summary["E_bare_cluster_eV"])

    h2min_path = base_dir / "h2_minima" / "summary.json"
    if not h2min_path.is_file():
        log.error(
            "h2_minima/summary.json not found — run step 075 first!\n"
            "  python 075_h2_minima.py"
        )
        sys.exit(1)
    h2_minima_list = load_json(h2min_path)

    # ── H2 gas reference ───────────────────────────────────────────────────────

    h2_cache = base_dir / "h2_minima" / "h2_gas.json"

    # Need ZPE(H2,g) only if corrections.mode == "explicit". Probe config now.
    _cor_block = cfg.get("microkinetics", {}).get("corrections", {})
    _need_zpe_h2 = (str(_cor_block.get("mode", "manual")).lower() == "explicit")
    h2_gas_data = compute_h2_gas_reference(
        cfg["nep"]["potential_file"],
        cfg["nep"]["device"],
        h2_cache,
        compute_zpe=_need_zpe_h2,
    )
    h2_gas_energy = float(h2_gas_data["E_h2_gas_eV"])
    h2_gas_zpe = float(h2_gas_data["zpe_eV"]) if "zpe_eV" in h2_gas_data else None

    # ── MicrokineticsConfig ────────────────────────────────────────────────────

    mkcfg = MicrokineticsConfig.from_cfg(cfg)

    # validate T_K in vibs temperatures
    T_K = mkcfg.T_K
    vib_temps = list(vibs_summary.get("transitions", [{}])[0].get("k_fwd_per_T", {}).keys()) \
                if vibs_summary.get("transitions") else []
    T_str = str(T_K)
    if vib_temps and T_str not in vib_temps:
        # check int form
        T_int = str(int(T_K)) if T_K == int(T_K) else None
        if not T_int or T_int not in vib_temps:
            log.error(
                "T_K=%.2f not found in vibs/summary.json temperature grid: %s\n"
                "Add %.2f to analysis.temperatures in config.yaml and rerun steps 04–05.",
                T_K, vib_temps, T_K
            )
            sys.exit(1)

    # ── adsorption free energies ───────────────────────────────────────────────

    if mkcfg.corrections_mode == "manual":
        dG_ads_H  = compute_dG_ads_H(types, E_bare, h2_gas_energy,
                                     mode="manual", corr_H=mkcfg.corr_H_eV)
        dG_ads_H2 = compute_dG_ads_H2(h2_minima_list, E_bare, h2_gas_energy,
                                      mode="manual", corr_H2=mkcfg.corr_H2_eV)

        # Per-type ZPE deviation patch (manual mode only).
        # Subtract-mean preserves only INTER-type ZPE differences; absolute
        # binding is set by the constant corr_H. In explicit mode this would
        # double-count ZPE, hence the branch.
        zpe_cfg = cfg.get("microkinetics", {}).get("zpe_corrections", {})
        if zpe_cfg.get("enabled", False):
            vibs_dir = base_dir / "vibs"
            zero_thr = float(cfg.get("vibrations", {}).get("zero_threshold_cm", 10.0))
            zpe_per_type = _load_per_type_zpe(vibs_dir, types, zero_thr)
            if len(zpe_per_type) == len(types):
                zpe_mean = float(np.mean(list(zpe_per_type.values())))
                for tid, zpe in zpe_per_type.items():
                    if tid in dG_ads_H:
                        delta = zpe - zpe_mean
                        dG_ads_H[tid] += delta
                log.info("Per-type ZPE applied (deviation from mean %.4f eV): %s",
                         zpe_mean,
                         {k: f"{zpe_per_type[k]-zpe_mean:+.4f}" for k in zpe_per_type})
            else:
                log.warning("ZPE: only %d/%d types found, skipping correction",
                            len(zpe_per_type), len(types))

    elif mkcfg.corrections_mode == "explicit":
        # Load ZPEs computed in step 4. Hard-fail if missing — no silent fallback
        # to manual numbers, since the whole point of explicit is self-consistency.
        bare_npz = base_dir / "vibs" / "bare_cluster.npz"
        if not bare_npz.is_file():
            log.error(
                "corrections.mode='explicit' but %s is missing.\n"
                "Re-run step 4 (04_vibrations.py) so that the bare-cluster "
                "Hessian is computed.", bare_npz
            )
            sys.exit(1)
        zpe_bare = float(np.load(bare_npz)["zpe_eV"])

        if h2_gas_zpe is None:
            log.error("corrections.mode='explicit' requires ZPE(H2,gas) but "
                      "h2_gas.json has no 'zpe_eV' field. Delete %s and rerun "
                      "step 8 to force recomputation.", h2_cache)
            sys.exit(1)

        vibs_summary_dict = vibs_summary if isinstance(vibs_summary, dict) else {}
        type_zpe_dict_raw = vibs_summary_dict.get("type_zpe_eV", {}) or {}
        type_h2_zpe_raw   = vibs_summary_dict.get("type_h2_zpe_eV", {}) or {}
        type_zpe_dict  = {int(k): float(v) for k, v in type_zpe_dict_raw.items()}
        type_h2_zpe    = {int(k): float(v) for k, v in type_h2_zpe_raw.items()}

        if not type_zpe_dict:
            log.error(
                "corrections.mode='explicit' but type_zpe_eV missing from "
                "vibs/summary.json. Re-run step 4 with current code so per-type "
                "ZPEs are written."
            )
            sys.exit(1)

        T_S_H2 = mkcfg.T_S_H2_gas_eV
        log.info("Explicit corrections: ZPE(bare)=%.4f eV, ZPE(H2,g)=%.4f eV, "
                 "0.5*T*S(H2,g)=%.4f eV", zpe_bare, h2_gas_zpe, 0.5*T_S_H2)

        dG_ads_H = compute_dG_ads_H(
            types, E_bare, h2_gas_energy,
            mode="explicit",
            zpe_bare_eV=zpe_bare,
            zpe_H2_gas_eV=h2_gas_zpe,
            zpe_cluster_H_per_type=type_zpe_dict,
            T_S_H2_gas_eV=T_S_H2,
        )
        dG_ads_H2 = compute_dG_ads_H2(
            h2_minima_list, E_bare, h2_gas_energy,
            mode="explicit",
            zpe_bare_eV=zpe_bare,
            zpe_H2_gas_eV=h2_gas_zpe,
            zpe_cluster_H2_per_type=type_h2_zpe,
            T_S_H2_gas_eV=T_S_H2,
        )

        # Diagnostic: per-type explicit correction added to base
        for t in types:
            tid = int(t["type_id"])
            if tid in type_zpe_dict:
                dZPE = type_zpe_dict[tid] - zpe_bare - 0.5 * h2_gas_zpe
                log.info("type %s: dZPE_H=%+.4f eV, total H correction=%+.4f eV",
                         t["type_label"], dZPE, dZPE + 0.5 * T_S_H2)

    else:
        log.error("Unknown corrections.mode: %s", mkcfg.corrections_mode)
        sys.exit(1)

    log.info("dG_ads_H  per type: %s", {k: f"{v:+.3f}" for k, v in dG_ads_H.items()})
    log.info("dG_ads_H2 per type: %s", {k: f"{v:+.3f}" for k, v in dG_ads_H2.items()})

    types_with_h2 = set(dG_ads_H2.keys())
    types_without_h2 = [t["type_label"] for t in types
                        if int(t["type_id"]) not in types_with_h2]
    if types_without_h2:
        log.warning("Types without H2* channel (no Heyrovsky/Tafel): %s",
                    types_without_h2)

    # ── hop table ─────────────────────────────────────────────────────────────

    wigner_enabled = cfg.get("microkinetics", {}).get("wigner", {}).get("enabled", False)
    hop_at_T = build_hop_table(vibs_summary, transitions_graph, T_K,
                               wigner=wigner_enabled)
    log.info("Loaded %d hop edges at T=%.2f K  (Wigner=%s)",
             len(hop_at_T), T_K, wigner_enabled)

    # ── build model ──────────────────────────────────────────────────────────

    model = CoupledHERModel(
        types=types,
        transitions=transitions_graph,
        hop_at_T=hop_at_T,
        dG_ads_H=dG_ads_H,
        dG_ads_H2=dG_ads_H2,
        cfg=mkcfg,
    )

    # ── sweep U ──────────────────────────────────────────────────────────────

    mk = cfg["microkinetics"]
    U_min  = float(mk["U_min"])
    U_max  = float(mk["U_max"])
    U_step = float(mk["U_step"])
    U_grid = np.arange(U_min, U_max + U_step * 0.5, U_step)

    log.info("Sweeping U: %.2f → %.2f V  (%d points)  mechanism=%s",
             U_min, U_max, len(U_grid), mkcfg.mechanism)

    sweep = model.sweep_U(U_grid)

    # ── write j_vs_U.csv ──────────────────────────────────────────────────────

    header_j = ["U_V", "J_total_mA_cm2", "J_V_mA_cm2",
                 "J_H_mA_cm2", "J_T_mA_cm2", "J_des_mA_cm2"]
    rows_j = [
        [f"{U:.4f}", f"{jt:.6e}", f"{jv:.6e}", f"{jh:.6e}", f"{jtf:.6e}", f"{jd:.6e}"]
        for U, jt, jv, jh, jtf, jd in zip(
            sweep["U_grid"], sweep["J_total"], sweep["J_V"],
            sweep["J_H"],    sweep["J_T"],     sweep["J_des"],
        )
    ]
    j_path = out_dir / "j_vs_U.csv"
    _write_csv(j_path, header_j, rows_j)
    log.info("Wrote %s", j_path)

    # ── write coverages.csv ───────────────────────────────────────────────────

    cov_keys = list(sweep["coverages"].keys())
    header_cov = ["U_V"] + cov_keys
    rows_cov = []
    for ui, U in enumerate(sweep["U_grid"]):
        row = [f"{U:.4f}"] + [f"{sweep['coverages'][k][ui]:.6f}" for k in cov_keys]
        rows_cov.append(row)
    cov_path = out_dir / "coverages.csv"
    _write_csv(cov_path, header_cov, rows_cov)
    log.info("Wrote %s", cov_path)

    # ── Tafel metrics ─────────────────────────────────────────────────────────

    metrics = tafel_metrics(sweep["U_grid"], sweep["J_total"])
    dump_json(metrics, out_dir / "tafel_metrics.json")
    _eta10_str = f"{metrics['eta10_V']:.3f} V" if metrics.get("eta10_V") is not None else "not reached"
    _j0_str    = f"{metrics['j0_mA_cm2']:.2e}" if metrics.get("j0_mA_cm2") is not None else "n/a"
    _sl_str    = f"{metrics['tafel_slope_mVdec']:.1f}" if metrics.get("tafel_slope_mVdec") is not None else "n/a"
    log.info("Tafel metrics: j0=%s mA/cm2  eta10=%s  slope=%s mV/dec",
             _j0_str, _eta10_str, _sl_str)

    # ── k_HER from this run ───────────────────────────────────────────────────

    _e  = 1.60218e-19
    rho = mkcfg.sites_per_cm2
    eta10 = metrics.get("eta10_V")
    if eta10 is not None:
        U_at_eta10 = -abs(eta10)
        J_at_eta10 = float(np.interp(U_at_eta10, sweep["U_grid"], sweep["J_total"]))
        k_HER_NEP = J_at_eta10 * 1e-3 / (2.0 * _e * rho)
    else:
        J_at_eta10 = None
        k_HER_NEP  = None

    # load k_hop from final_summary if available
    fs_path = base_dir / "report" / "final_summary.json"
    k_hop_300 = None
    if fs_path.is_file():
        fs = load_json(fs_path)
        temps = fs.get("temperatures", [])
        if "300" in [str(t) for t in temps]:
            idx = [str(t) for t in temps].index("300")
            k_hop_300 = fs.get("k_hop_per_T", [None]*len(temps))[idx]

    ratio = (k_hop_300 / k_HER_NEP) if (k_hop_300 and k_HER_NEP) else None

    # ── summary.json ──────────────────────────────────────────────────────────

    summary = {
        "mechanism":        mkcfg.mechanism,
        "T_K":              T_K,
        "E_bare_eV":        E_bare,
        "E_H2_gas_eV":      h2_gas_energy,
        "dG_ads_H_per_type":  {str(k): round(v, 6) for k, v in dG_ads_H.items()},
        "dG_ads_H2_per_type": {str(k): round(v, 6) for k, v in dG_ads_H2.items()},
        "n_hop_edges":      len(hop_at_T),
        "k_hop_scaling":    mkcfg.k_hop_scaling,
        "weighting":        mkcfg.weighting,
        "tafel_metrics":    metrics,
        "k_HER_NEP_invs":   k_HER_NEP,
        "k_hop_300K_invs":  k_hop_300,
        "k_hop_over_k_HER": ratio,
        "J_at_eta10_mA_cm2": J_at_eta10,
        "bep": {
            "G0_V_eV":   mkcfg.G0_V_eV,
            "G0_H_eV":   mkcfg.G0_H_eV,
            "G0_T_eV":   mkcfg.G0_T_eV,
            "G0_des_eV": mkcfg.G0_des_eV,
            "alpha":     mkcfg.alpha,
            "nu_invs":   mkcfg.nu_invs,
        },
        "corrections": {
            "corr_H_eV":  mkcfg.corr_H_eV,
            "corr_H2_eV": mkcfg.corr_H2_eV,
        },
    }
    dump_json(summary, summary_path)
    log.info("Wrote %s", summary_path)

    # ── print headline numbers ────────────────────────────────────────────────

    log.info("=" * 60)
    log.info("Coupled microkinetics results  (mechanism=%s, T=%.2f K)",
             mkcfg.mechanism, T_K)
    if k_HER_NEP:
        log.info("  k_HER (NEP, η₁₀) = %.2e s⁻¹", k_HER_NEP)
    if k_hop_300:
        log.info("  k_hop (300 K)     = %.2e s⁻¹", k_hop_300)
    if ratio:
        log.info("  k_hop / k_HER     = %.2e", ratio)
    log.info("  j₀                = %s mA/cm²", _j0_str)
    log.info("  η₁₀               = %s", _eta10_str)
    log.info("  Tafel slope        = %s mV/dec", _sl_str)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
