#!/usr/bin/env python3
"""
Step 09: Per-site kinetics plots (PNG).

For each active site type, generates a 2-panel PNG:
  Panel 1 — coverages θ_H, θ_H₂, θ_* vs U
  Panel 2 — elementary rates (log scale):
             r_Vf (Volmer fwd), r_Vb (Volmer bwd),
             r_Hf (Heyrovsky fwd), r_des (H₂* desorption),
             r_diff_out (net diffusion out of this type)

Reads  : results/microkinetics/{coverages.csv, summary.json}
         + pipeline outputs to rebuild CoupledHERModel
Writes : results/microkinetics/site_kinetics_{LABEL}.png  (one per type)

Run    : python 09_plot_site_kinetics.py
         python 09_plot_site_kinetics.py --force   # rerun even if PNGs exist
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from utils.io_helpers import setup_logging, load_config, load_json, ensure_dir
from utils.microkinetics import (
    CoupledHERModel,
    MicrokineticsConfig,
    build_hop_table,
)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib is required:  pip install matplotlib --break-system-packages")
    sys.exit(1)

log = logging.getLogger("09_plot_site_kinetics")

# colour palette matching 06_visualize.py
PALETTE = ['#f59e0b', '#b45309', '#10b981', '#6ee7b7', '#3b82f6',
           '#8b5cf6', '#7c3aed', '#f43f5e', '#ec4899', '#14b8a6',
           '#f97316', '#64748b']



def plot_site(label: str, U_arr: np.ndarray,
              cov_history: list[dict],   # list of per_type_rates dicts, one per U
              color: str,
              out_path: Path,
              eta10_V: float | None = None,
              theta_H_isolated: np.ndarray | None = None) -> None:
    """Create and save 2-panel PNG for one site type."""
    fields_cov  = ("theta_H", "theta_H2", "theta_star")
    fields_rate = ("r_Vf", "r_Vb", "r_Hf", "r_des", "r_hop_out", "r_hop_in")

    series: dict[str, list[float]] = {k: [] for k in fields_cov + fields_rate}
    for state_dict in cov_history:
        d = state_dict.get(label, {})
        for k in series:
            series[k].append(d.get(k, np.nan))

    tH  = np.array(series["theta_H"])
    tH2 = np.array(series["theta_H2"])
    tS  = np.array(series["theta_star"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(f"Site kinetics — type {label}", fontsize=12, color=color, y=1.00)

    # ── Panel 1: coverages (log scale) ────────────────────────────────────────
    ax = axes[0]

    # markers every ~10 points so overlapping lines are distinguishable
    me = max(1, len(U_arr) // 10)

    ax.semilogy(U_arr, tH, color=color, lw=2.0,
                marker="o", markersize=4, markevery=me,
                label=r"$\theta_H$ (coupled)")
    ax.semilogy(U_arr, np.maximum(tH2, 1e-20), color=color, lw=1.5, ls="--",
                marker="s", markersize=3, markevery=me,
                label=r"$\theta_{H_2^*}$")
    ax.semilogy(U_arr, np.maximum(tS,  1e-20), color="#6b7280", lw=1.5, ls=":",
                marker="^", markersize=3, markevery=me,
                label=r"$\theta_*$")

    if theta_H_isolated is not None:
        ax.semilogy(U_arr, theta_H_isolated, color=color, lw=1.2, ls=(0, (5, 3)),
                    alpha=0.55,
                    label=r"$\theta_H^{\rm iso}$ (no diffusion)")

    ax.set_xlabel("U vs RHE (V)")
    ax.set_ylabel("Coverage (log scale)")
    ax.set_title("Coverage vs potential")
    ax.set_xlim(U_arr.min(), U_arr.max())

    # auto y-lim: show range from 1e-2 below minimum to 2
    valid = tH[tH > 0]
    ybot = 10 ** (np.floor(np.log10(valid.min())) - 1) if valid.size else 1e-8
    ax.set_ylim(ybot, 2.0)

    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, which="both", alpha=0.25, lw=0.5)

    if eta10_V is not None:
        ax.axvline(-abs(eta10_V), color="#ef4444", lw=1, ls=":", alpha=0.7)
        ax.text(-abs(eta10_V), ax.get_ylim()[1] * 0.6,
                " η₁₀", color="#ef4444", fontsize=8, va="top")

    # ── Panel 2: rates (log scale) with markers ───────────────────────────────
    ax2 = axes[1]

    # each entry: (key, legend label, color, linestyle, marker)
    rate_meta = [
        ("r_Vf",      r"Volmer fwd  $r_V^+$",        color,     "-",   "o"),
        ("r_Vb",      r"Volmer bwd  $r_V^-$",        color,     "--",  "s"),
        ("r_Hf",      r"Heyrovsky   $r_H^+$",        "#3b82f6", "-",   "^"),
        ("r_des",     r"H₂ des. $r_{\rm des}$",      "#10b981", "-",   "D"),
        ("r_hop_out", r"Diff. out $r_{\rm hop}^{+}$","#f59e0b", "-.",  "v"),
        ("r_hop_in",  r"Diff. in  $r_{\rm hop}^{-}$","#ec4899", "-.",  "P"),
    ]
    for key, label_r, col_r, ls_r, mk_r in rate_meta:
        vals = np.array(series[key])
        pos = vals > 0
        if pos.any():
            ax2.semilogy(U_arr[pos], vals[pos], color=col_r, lw=1.8,
                         ls=ls_r, marker=mk_r, markersize=4, markevery=me,
                         label=label_r)
        neg = vals < 0
        if neg.any():
            ax2.semilogy(U_arr[neg], -vals[neg], color=col_r, lw=0.8,
                         ls=":", alpha=0.4)

    ax2.set_xlabel("U vs RHE (V)")
    ax2.set_ylabel(r"Rate  (s$^{-1}$)")
    ax2.set_title("Elementary rates vs potential")
    ax2.legend(fontsize=7.5, loc="upper left", ncol=2)
    ax2.set_xlim(U_arr.min(), U_arr.max())
    ax2.grid(True, which="both", alpha=0.25, lw=0.5)

    if eta10_V is not None:
        ax2.axvline(-abs(eta10_V), color="#ef4444", lw=1, ls=":", alpha=0.7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 09: per-site kinetics plots")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing PNGs")
    args = parser.parse_args()

    cfg      = load_config()
    setup_logging(cfg["io"]["log_level"])
    base_dir = Path(cfg["io"]["results_dir"])
    mk_dir   = base_dir / "microkinetics"

    if not (mk_dir / "summary.json").is_file():
        log.error("microkinetics/summary.json not found — run step 08 first")
        sys.exit(1)

    # ── load pipeline outputs ──────────────────────────────────────────────────
    summary      = load_json(mk_dir / "summary.json")
    all_types    = load_json(base_dir / "elementary" / "all_types.json").get("types", [])
    transitions  = load_json(base_dir / "graph" / "transitions.json").get("transitions", [])
    vibs_summary = load_json(base_dir / "vibs" / "summary.json")
    minima_sum   = load_json(base_dir / "minima" / "summary.json")
    E_bare       = float(minima_sum["E_bare_cluster_eV"])

    from utils.microkinetics import (
        compute_dG_ads_H, compute_dG_ads_H2,
        compute_h2_gas_reference,
    )
    h2_cache     = base_dir / "h2_minima" / "h2_gas.json"
    h2_gas_E     = float(compute_h2_gas_reference(cfg["nep"]["potential_file"],
                                                   cfg["nep"]["device"], h2_cache)["E_h2_gas_eV"])
    h2_minima    = load_json(base_dir / "h2_minima" / "summary.json")

    # ── build model ────────────────────────────────────────────────────────────
    mkcfg     = MicrokineticsConfig.from_cfg(cfg)
    T_K       = mkcfg.T_K
    # Site-kinetics visualization uses manual corrections only (the
    # explicit-mode path lives in 08_microkinetics.py).
    dG_ads_H  = compute_dG_ads_H(all_types, E_bare, h2_gas_E,
                                 mode="manual", corr_H=mkcfg.corr_H_eV)
    dG_ads_H2 = compute_dG_ads_H2(h2_minima, E_bare, h2_gas_E,
                                  mode="manual", corr_H2=mkcfg.corr_H2_eV)
    hop_at_T  = build_hop_table(vibs_summary, transitions, T_K)

    model = CoupledHERModel(
        types=all_types,
        transitions=transitions,
        hop_at_T=hop_at_T,
        dG_ads_H=dG_ads_H,
        dG_ads_H2=dG_ads_H2,
        cfg=mkcfg,
    )

    # ── build U sweep ──────────────────────────────────────────────────────────
    mk_raw  = cfg.get("microkinetics", {})
    U_min   = float(mk_raw.get("U_min", -0.6))
    U_max   = float(mk_raw.get("U_max", 0.0))
    U_step  = float(mk_raw.get("U_step", 0.01))
    U_grid  = np.arange(U_min, U_max + U_step * 0.5, U_step)

    log.info("Sweeping U  %.2f → %.2f V  (%d pts)  rebuilding per_type_rates ...",
             U_min, U_max, len(U_grid))

    sweep = model.sweep_U(U_grid)

    # compute per_type_rates for every U point (coupled steady state)
    cov_history: list[dict] = []
    for state in sweep["states"]:
        cov_history.append(model.per_type_rates(state))

    # isolated single-site theta_H (no diffusion): shape (nU, N)
    # model._initial_guess uses kVf/(kVf+kVb+kHeff) per type, no hop coupling
    isolated_H = np.array([model._initial_guess(U) for U in U_grid])

    eta10 = summary.get("tafel_metrics", {}).get("eta10_V")

    # ── one PNG per type ───────────────────────────────────────────────────────
    type_labels = [t.get("type_label", str(t["type_id"])) for t in all_types]
    out_dir     = ensure_dir(mk_dir)

    for ci, lbl in enumerate(type_labels):
        out_path = out_dir / f"site_kinetics_{lbl}.png"
        if out_path.is_file() and not args.force:
            log.info("  %s exists — skipping (--force to overwrite)", out_path.name)
            continue
        color = PALETTE[ci % len(PALETTE)]
        plot_site(lbl, U_grid, cov_history, color, out_path,
                  eta10_V=eta10,
                  theta_H_isolated=isolated_H[:, ci])

    log.info("Done.  PNG files in %s", out_dir)


if __name__ == "__main__":
    main()
