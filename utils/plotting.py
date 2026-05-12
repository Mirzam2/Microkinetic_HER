"""Plotting utilities."""
from __future__ import annotations
from pathlib import Path
import numpy as np

def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt

def plot_neb_profiles(neb_dir: Path, out_path: Path):
    """Overlay all NEB energy profiles on one figure."""
    plt = _setup()
    fig, ax = plt.subplots(figsize=(8, 5))

    for path_dir in sorted(neb_dir.glob("path_*")):
        prof = path_dir / "profile.csv"
        if not prof.is_file():
            continue
        data = np.loadtxt(prof, delimiter=",", skiprows=1)
        x = data[:, 0] / (data[:, 0].max() if data[:, 0].max() > 0 else 1)
        ax.plot(x, data[:, 2], "o-", label=path_dir.name, markersize=4)

    ax.set_xlabel("reaction coordinate (normalised)")
    ax.set_ylabel(r"$\Delta E$ (eV)")
    ax.set_title("NEB profiles, all pairs")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def plot_arrhenius(rates_csv: Path, temperatures, out_path: Path,
                   k_HER: float | None = None, k_HER_label: str = ""):
    """
    Plot per-pair k_fwd(T) on Arrhenius axes.
    """
    import csv
    plt = _setup()
    fig, ax = plt.subplots(figsize=(7.5, 5))

    rows = []
    if not rates_csv.is_file():
        print(f"Warning: {rates_csv} not found, skipping plot.")
        return

    with open(rates_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    inv_T = 1.0 / np.array(temperatures)
    for row in rows:
        try:
            # Исправлено: используем корректные ключи из вашего CSV
            t_a = row.get('type_alpha', 'unknown')
            t_b = row.get('type_beta', 'unknown')
            ea = float(row['Ea_fwd_eV'])
            
            ks = [float(row[f"k_fwd_T{T}"]) for T in temperatures]
            
            ax.plot(inv_T * 1000, ks, "o-",
                    label=f"{t_a}->{t_b} ({ea:.2f} eV)",
                    markersize=4, alpha=0.7)
        except (KeyError, ValueError) as e:
            continue

    if k_HER is not None:
        ax.axhline(k_HER, color="red", ls="--", lw=1.3,
                   label=f"k_HER ref ({k_HER_label})")

    ax.set_yscale("log")
    ax.set_xlabel(r"$1000/T$ (K$^{-1}$)")
    ax.set_ylabel(r"hop rate $k$ (s$^{-1}$)")
    ax.set_title("Arrhenius plot of H-diffusion rates")
    ax.legend(fontsize=7, ncol=2, loc="best")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def plot_site_graph(minima_summary: dict, neb_summary: dict, out_path: Path):
    """
    2D projection of the cluster + H sites with edges labelled by Ea.
    """
    plt = _setup()
    
    # В новых версиях кода данные лежат в 'minima', проверяем это
    min_list = minima_summary.get("minima", [])
    if not min_list:
        return
        
    n = len(min_list)
    H = np.array([m["h_position_cluster_frame"] for m in min_list])

    Hc = H - H.mean(axis=0)
    proj = np.zeros((n, 2))
    if n == 1:
        pass
    elif n == 2:
        d = np.linalg.norm(Hc[1] - Hc[0])
        proj[0] = (-d / 2, 0.0)
        proj[1] = (d / 2, 0.0)
    else:
        try:
            _, _, Vt = np.linalg.svd(Hc, full_matrices=False)
            proj = Hc @ Vt.T[:, :2]
        except np.linalg.LinAlgError:
            proj = Hc[:, :2]

    fig, ax = plt.subplots(figsize=(7, 6))
    
    # Рисуем узлы (типы сайтов)
    for k, (x, y) in enumerate(proj):
        # Если в minima_summary есть 'type_id', используем его для текста
        tid = min_list[k].get("type_id", k)
        ax.plot(x, y, "o", color="tab:blue", markersize=14, zorder=3)
        ax.text(x, y, str(tid), color="white", ha="center", va="center",
                fontsize=9, zorder=4)

    # Рисуем ребра (переходы)
    # Исправлено: ваш код сохраняет это в 'transitions', а не в 'pairs'
    transitions = neb_summary.get("transitions", neb_summary.get("pairs", []))
    
    # Нужно сопоставить type_id с индексом в массиве proj
    type_to_idx = {m.get("type_id", i): i for i, m in enumerate(min_list)}

    for entry in transitions:
        # Пытаемся достать ключи type_alpha/beta или i/j
        t_a = entry.get("type_alpha", entry.get("i"))
        t_b = entry.get("type_beta", entry.get("j"))
        
        if t_a is None or t_b is None or t_a not in type_to_idx or t_b not in type_to_idx:
            continue
            
        idx_a = type_to_idx[t_a]
        idx_b = type_to_idx[t_b]
        
        Ea = entry.get("Ea_fwd_eV", 0.0)
        
        x0, y0 = proj[idx_a]
        x1, y1 = proj[idx_b]
        
        ax.plot([x0, x1], [y0, y1], "-", color="tab:gray",
                lw=max(0.5, 3 - Ea), alpha=0.6, zorder=2)
        
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        ax.text(xm, ym, f"{Ea:.2f}", fontsize=7,
                ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=0.8, pad=1.5))

    ax.set_aspect("equal")
    ax.set_title("Diffusion graph (PCA projection of H sites)")
    ax.set_xlabel("PC1 (Å)")
    ax.set_ylabel("PC2 (Å)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)