"""
Coupled diffusion + HER microkinetics on type-graph.

Reaction set (mechanism switch: V | VH | VHT):
  Volmer    : * + H+ + e-  -> H*_a           (always on)
  Heyrovsky : H*_a + H+ + e- -> H2*_a        (VH, VHT)
  Tafel     : H*_a + H*_b -> H2*_g + *_other (VHT only)
  Desorption: H2*_a -> H2(g) + *_a           (on if H2* channel active)
  Hop       : H*_a + *_b <-> *_a + H*_b      (always, from vibs/summary.json)

Unknowns: theta_H[a] per type  (N equations).
QSSA for theta_H2: kDf >> all other rates, so theta_H2 is eliminated analytically.
  theta_H2[a] = (kHf[a]*theta_H[a] + r_T_owned[a]) / kDf[a]
This avoids the 10^12 condition number that kills TRF when solving the 2N system.

BEP barriers:
  G_act_fwd = max(0, G0 + alpha * dG)
  G_act_bwd = max(0, G0 - (1-alpha) * dG)
  k = nu * exp(-G_act / kT)

Master equation (H balance, steady state):
  r_V[a] - r_H_consume[a] - r_T_fwd_consume[a] - r_diff[a] = 0
where r_H_consume[a] = kHf[a]*theta_H[a]  (Heyrovsky net, simplified by QSSA)
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

log = logging.getLogger("microkinetics")

kB = 8.617333e-5  # eV/K
_e = 1.60218e-19  # C


# ── config dataclass ──────────────────────────────────────────────────────────

@dataclass
class MicrokineticsConfig:
    mechanism: str        # "V" | "VH" | "VHT"
    T_K: float
    G0_V_eV: float
    G0_H_eV: float
    G0_T_eV: float
    G0_des_eV: float
    alpha: float
    nu_invs: float
    # corrections: two modes
    corrections_mode: str   # "manual" | "explicit"
    corr_H_eV: float        # manual mode: corr_H_eV
    corr_H2_eV: float       # manual mode: corr_H2_eV
    T_S_H2_gas_eV: float    # explicit mode: T*S(H2,g) ideal gas at T,p (literature)
    include_surface_vib_S: bool  # explicit mode: include vib entropy of H*/H2* on surface
    sites_per_cm2: float
    weighting: str          # "multiplicity" | "uniform" | "boltzmann"
    p_H2_ref: float
    solver_tol: float
    solver_maxiter: int
    k_hop_scaling: float

    @classmethod
    def from_cfg(cls, cfg: dict) -> "MicrokineticsConfig":
        mk  = cfg["microkinetics"]
        bep = mk["bep"]
        cor = mk["corrections"]
        sol = mk["solver"]

        # Support both legacy flat layout (corr_H_eV at top of cor) and new nested layout.
        if "mode" in cor:
            mode = str(cor["mode"]).lower()
            manual = cor.get("manual", {})
            explicit = cor.get("explicit", {})
            corr_H = float(manual.get("corr_H_eV", 0.0))
            corr_H2 = float(manual.get("corr_H2_eV", 0.0))
            T_S_H2 = float(explicit.get("T_S_H2_gas_eV", 0.404))
            include_vib_S = bool(explicit.get("include_surface_vib_S", False))
        else:
            # Legacy: flat manual values, no explicit mode possible
            mode = "manual"
            corr_H = float(cor.get("corr_H_eV", 0.0))
            corr_H2 = float(cor.get("corr_H2_eV", 0.0))
            T_S_H2 = 0.404
            include_vib_S = False

        if mode not in ("manual", "explicit"):
            raise ValueError(f"corrections.mode must be 'manual' or 'explicit', got {mode!r}")

        return cls(
            mechanism      = mk["mechanism"],
            T_K            = float(mk["T_K"]),
            G0_V_eV        = float(bep["G0_V_eV"]),
            G0_H_eV        = float(bep["G0_H_eV"]),
            G0_T_eV        = float(bep["G0_T_eV"]),
            G0_des_eV      = float(bep["G0_des_eV"]),
            alpha          = float(bep["alpha"]),
            nu_invs        = float(bep["nu_invs"]),
            corrections_mode      = mode,
            corr_H_eV             = corr_H,
            corr_H2_eV            = corr_H2,
            T_S_H2_gas_eV         = T_S_H2,
            include_surface_vib_S = include_vib_S,
            sites_per_cm2  = float(mk["density"]["sites_per_cm2"]),
            weighting      = mk.get("weighting", "multiplicity"),
            p_H2_ref       = float(mk.get("p_H2_ref", 0.0)),
            solver_tol     = float(sol["tol"]),
            solver_maxiter = int(sol["maxiter"]),
            k_hop_scaling  = float(mk.get("k_hop_scaling", 1.0)),
        )


# ── H2 gas reference ──────────────────────────────────────────────────────────

def compute_h2_gas_reference(potential_file: str, device: str,
                              cache_path: Path,
                              compute_zpe: bool = False) -> dict:
    """Relax isolated H2 in a vacuum box, cache E (and optionally ZPE).

    Returns dict with keys: E_h2_gas_eV, optionally zpe_eV.
    Backwards compatible: callers asking for energy only still work via
    the returned dict; legacy float return removed but cache file format
    preserved.
    """
    cache_path = Path(cache_path)
    if cache_path.is_file():
        with open(cache_path) as f:
            data = json.load(f)
        if compute_zpe and "zpe_eV" not in data:
            log.info("H2 gas cache missing zpe_eV; recomputing ZPE.")
        else:
            log.info("H2 gas reference from cache: E=%.6f eV%s",
                     data["E_h2_gas_eV"],
                     f"  ZPE={data['zpe_eV']:.4f} eV" if "zpe_eV" in data else "")
            return data

    from ase import Atoms
    from ase.optimize import BFGS
    from ase.constraints import FixCom
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from nep_calculator import make_calculator

    h2 = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
    h2.center(vacuum=12.0)
    h2.calc = make_calculator(potential_file, device)
    h2.set_constraint(FixCom())
    opt = BFGS(h2, logfile=None)
    opt.run(fmax=0.01, steps=300)
    E = float(h2.get_potential_energy())

    data = {"E_h2_gas_eV": E}

    if compute_zpe:
        # Finite-difference Hessian on the 2-atom H2 molecule (free in vacuum).
        # Diagonalize, take real positive modes, sum hv/2 in eV.
        from ase.vibrations import Vibrations
        import tempfile, os, shutil
        h2.set_constraint()  # remove FixCom for vibration analysis
        tmpdir = tempfile.mkdtemp(prefix="h2_vib_")
        try:
            vib = Vibrations(h2, name=os.path.join(tmpdir, "vib"))
            vib.run()
            freqs_eV = vib.get_energies()  # complex array, eV
            # Keep real positive modes (stretch ~ 0.54 eV for H2)
            real_pos = np.array([float(np.real(f)) for f in freqs_eV
                                  if np.imag(f) == 0.0 and np.real(f) > 0.0])
            zpe = float(0.5 * real_pos.sum())
            data["zpe_eV"] = zpe
            log.info("H2 gas ZPE computed: %.4f eV  (from %d real modes)", zpe, len(real_pos))
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(data, f, indent=2)
    log.info("H2 gas reference computed: %.6f eV  → %s", E, cache_path)
    return data


# ── adsorption free energies ──────────────────────────────────────────────────

def compute_dG_ads_H(types: list[dict], E_bare: float,
                     E_H2_gas: float,
                     *,
                     mode: str = "manual",
                     corr_H: float = 0.0,
                     zpe_bare_eV: float | None = None,
                     zpe_H2_gas_eV: float | None = None,
                     zpe_cluster_H_per_type: dict[int, float] | None = None,
                     T_S_H2_gas_eV: float = 0.404) -> dict[int, float]:
    """ΔG_ads_H[type_id].

    manual:
      = E(cluster+H) - E_bare - 0.5*E_H2_gas + corr_H

    explicit:
      = E(cluster+H) - E_bare - 0.5*E_H2_gas
        + (ZPE(cluster+H) - ZPE(cluster_bare) - 0.5*ZPE(H2_gas))
        + 0.5 * T*S(H2_gas)
    """
    out = {}
    for t in types:
        tid = int(t["type_id"])
        E_ch = t.get("energy_eV")
        if E_ch is None:
            log.warning("type %s has no energy_eV, skipping", t.get("type_label"))
            continue
        base = float(E_ch) - E_bare - 0.5 * E_H2_gas
        if mode == "manual":
            out[tid] = base + corr_H
        elif mode == "explicit":
            if zpe_bare_eV is None or zpe_H2_gas_eV is None or zpe_cluster_H_per_type is None:
                raise ValueError(
                    "compute_dG_ads_H(mode='explicit') requires zpe_bare_eV, "
                    "zpe_H2_gas_eV, and zpe_cluster_H_per_type."
                )
            zpe_ch = zpe_cluster_H_per_type.get(tid)
            if zpe_ch is None:
                log.warning("type %s missing ZPE(cluster+H); skipping", t.get("type_label"))
                continue
            dZPE = float(zpe_ch) - float(zpe_bare_eV) - 0.5 * float(zpe_H2_gas_eV)
            out[tid] = base + dZPE + 0.5 * float(T_S_H2_gas_eV)
        else:
            raise ValueError(f"Unknown corrections mode: {mode!r}")
    return out


def compute_dG_ads_H2(h2_minima: list[dict], E_bare: float,
                      E_H2_gas: float,
                      *,
                      mode: str = "manual",
                      corr_H2: float = 0.0,
                      zpe_bare_eV: float | None = None,
                      zpe_H2_gas_eV: float | None = None,
                      zpe_cluster_H2_per_type: dict[int, float] | None = None,
                      T_S_H2_gas_eV: float = 0.404) -> dict[int, float]:
    """ΔG_ads_H2[type_id].

    manual:
      = E(cluster+H2) - E_bare - E_H2_gas + corr_H2

    explicit:
      = E(cluster+H2) - E_bare - E_H2_gas
        + (ZPE(cluster+H2) - ZPE(cluster_bare) - ZPE(H2_gas))
        + T*S(H2_gas)

    H2_DISSOCIATED: excluded (H-H bond broke → not a valid H2* state).
    H2_DESORBED_DURING_RELAX: treated as thermoneutral adsorption → dG = correction only.
    """
    out = {}
    for entry in h2_minima:
        tid   = int(entry["type_id"])
        flags = entry.get("flags") or []
        if "H2_DISSOCIATED" in flags:
            continue
        E_ch2 = entry.get("E_cluster_H2_eV")
        if E_ch2 is None:
            continue

        desorbed = "H2_DESORBED_DURING_RELAX" in flags

        if mode == "manual":
            if desorbed:
                out[tid] = float(corr_H2)
            else:
                out[tid] = float(E_ch2) - E_bare - E_H2_gas + corr_H2
        elif mode == "explicit":
            if zpe_bare_eV is None or zpe_H2_gas_eV is None or zpe_cluster_H2_per_type is None:
                raise ValueError(
                    "compute_dG_ads_H2(mode='explicit') requires zpe_bare_eV, "
                    "zpe_H2_gas_eV, and zpe_cluster_H2_per_type."
                )
            if desorbed:
                # H2 left the cluster: ZPE(cluster+H2) ≈ ZPE(bare) + ZPE(H2_gas),
                # so ΔZPE ≈ 0; only the gas-phase entropy contribution survives.
                out[tid] = float(T_S_H2_gas_eV)
            else:
                zpe_ch2 = zpe_cluster_H2_per_type.get(tid)
                if zpe_ch2 is None:
                    log.warning("type %s missing ZPE(cluster+H2); skipping", tid)
                    continue
                dZPE = float(zpe_ch2) - float(zpe_bare_eV) - float(zpe_H2_gas_eV)
                base = float(E_ch2) - E_bare - E_H2_gas
                out[tid] = base + dZPE + float(T_S_H2_gas_eV)
        else:
            raise ValueError(f"Unknown corrections mode: {mode!r}")
    return out


# ── hop table ────────────────────────────────────────────────────────────────

def _parse_class_from_segment_id(segment_id: str) -> int:
    """Extract transition_class integer from segment_id like 'path_A_B_c2_seg0'."""
    import re
    m = re.search(r"_c(\d+)_", segment_id)
    return int(m.group(1)) if m else 0


_HC_EV_CM = 1.2399e-4  # h*c in eV·cm (for Wigner and ZPE)


def build_hop_table(vibs_summary: dict, _transitions_graph: list[dict],
                    T_K: float,
                    wigner: bool = False,
                    ) -> dict[tuple[int, int, int], tuple[float, float]]:
    """
    Returns {(alpha, beta, transition_class): (k_fwd, k_bwd)} for T_K.

    transition_class is parsed from segment_id (pattern: path_A_B_cX_segY).
    Drops edges where nu0 is null.
    When multiple segments map to the same (alpha, beta, class), the one with
    the highest forward rate is kept.

    wigner=True multiplies each rate by the Wigner tunneling correction
      kappa = 1 + (h*c*|nu*| / k_B*T)^2 / 24
    using the imaginary saddle frequency already stored in vibs/summary.json.
    """
    kT = kB * T_K
    table: dict[tuple[int, int, int], tuple[float, float]] = {}

    for tr in vibs_summary.get("transitions", []):
        if tr.get("nu0_fwd_invs") is None:
            log.debug("skipping null-nu0 segment %s", tr.get("segment_id"))
            continue

        a   = int(tr["type_alpha"])
        b   = int(tr["type_beta"])
        cid = _parse_class_from_segment_id(tr.get("segment_id", ""))

        kf_dict = tr.get("k_fwd_per_T", {})
        kb_dict = tr.get("k_bwd_per_T", {})

        T_str = str(T_K)
        if T_str not in kf_dict:
            T_str_int = str(int(T_K)) if T_K == int(T_K) else None
            if T_str_int and T_str_int in kf_dict:
                T_str = T_str_int
            else:
                available = list(kf_dict.keys())
                raise ValueError(
                    f"T_K={T_K} not found in k_fwd_per_T for segment "
                    f"{tr.get('segment_id')}. Available: {available}. "
                    "Add 298.15 to analysis.temperatures and rerun steps 04–05."
                )

        kf = float(kf_dict[T_str])
        kb = float(kb_dict[T_str])

        if wigner:
            nu_imag = abs(tr.get("imag_freq_at_saddle_cm") or 0.0)
            if nu_imag > 0:
                u_star = _HC_EV_CM * nu_imag / kT
                kappa = 1.0 + u_star ** 2 / 24.0
                kf *= kappa
                kb *= kappa

        # keep the entry with the highest forward rate for this (a, b, class)
        key = (a, b, cid)
        if key not in table or kf > table[key][0]:
            table[key] = (kf, kb)

    return table


def tafel_owner(dG_H2: dict[int, float], alpha_id: int, beta_id: int) -> int:
    """Return type_id that owns the H2* product (argmin dG_ads_H2 over {alpha, beta})."""
    ga = dG_H2.get(alpha_id, math.inf)
    gb = dG_H2.get(beta_id, math.inf)
    return alpha_id if ga <= gb else beta_id


def tafel_metrics(U_grid: np.ndarray, J_arr: np.ndarray) -> dict:
    """
    Fit Tafel slope and extract j0, eta10 from log|J| vs eta = -U.

    Sorting by eta and fitting the low-current (Tafel-linear) region only,
    avoiding saturation and solver-artefact tails.
    """
    pos = (J_arr > 0) & np.isfinite(J_arr)
    if pos.sum() < 4:
        return {"j0_mA_cm2": None, "eta10_V": None, "tafel_slope_mVdec": None}

    U_p   = U_grid[pos]
    J_p   = J_arr[pos]
    eta_p = -U_p  # overpotential, positive for cathodic

    # sort by eta ascending
    order  = np.argsort(eta_p)
    eta_s  = eta_p[order]
    J_s    = J_p[order]
    logJ_s = np.log10(J_s)

    # eta10: find crossing of J=10 via interpolation on sorted data
    target = 10.0
    eta10  = None
    if J_s.max() >= target and J_s.min() <= target:
        for k in range(len(J_s) - 1):
            if J_s[k] <= target <= J_s[k + 1]:
                frac = (target - J_s[k]) / (J_s[k + 1] - J_s[k] + 1e-300)
                eta10 = float(eta_s[k] + frac * (eta_s[k + 1] - eta_s[k]))
                break

    # Tafel fit: use the lower-J half (Tafel-linear region before saturation)
    j_median = float(np.median(J_s))
    tafel_mask = J_s <= j_median
    if tafel_mask.sum() < 3:
        tafel_mask = np.ones(len(J_s), dtype=bool)

    eta_fit  = eta_s[tafel_mask]
    logJ_fit = logJ_s[tafel_mask]

    try:
        coeffs = np.polyfit(eta_fit, logJ_fit, 1)
    except Exception:
        return {"j0_mA_cm2": None, "eta10_V": eta10, "tafel_slope_mVdec": None}

    slope_dec_per_V = coeffs[0]           # d(log10 J)/d(eta), units V⁻¹
    slope_mVdec = abs(1000.0 / slope_dec_per_V) if abs(slope_dec_per_V) > 1e-6 else None
    j0 = 10.0 ** coeffs[1]               # extrapolate to eta=0

    return {
        "j0_mA_cm2":         float(j0),
        "eta10_V":           eta10,
        "tafel_slope_mVdec": float(slope_mVdec) if slope_mVdec else None,
    }


# ── coupled model ─────────────────────────────────────────────────────────────

class CoupledHERModel:
    """
    Steady-state master-equation solver on the type graph.

    QSSA for H2*: kDf >> all other rates at T ~ 300 K with G0_des = 0 eV,
    so theta_H2[a] = (kHf[a]*theta_H[a] + r_T_owned[a]) / kDf[a].
    This eliminates the 2N stiff system and gives a well-conditioned N-equation
    system in theta_H only.

    Parameters
    ----------
    types : list of type dicts from all_types.json
    transitions : list of transition dicts from graph/transitions.json
    hop_at_T : {(alpha, beta, class): (k_fwd, k_bwd)} from build_hop_table
    dG_ads_H : {type_id: dG} from compute_dG_ads_H
    dG_ads_H2 : {type_id: dG} from compute_dG_ads_H2
    cfg : MicrokineticsConfig
    """

    def __init__(
        self,
        types: list[dict],
        transitions: list[dict],
        hop_at_T: dict,
        dG_ads_H: dict[int, float],
        dG_ads_H2: dict[int, float],
        cfg: MicrokineticsConfig,
    ):
        self.cfg = cfg
        self.N = len(types)
        self.types = types
        self.dG_H  = dG_ads_H
        self.dG_H2 = dG_ads_H2

        # type_id -> index in x vector
        self.ids  = [int(t["type_id"]) for t in types]
        self.mults = {int(t["type_id"]): int(t["multiplicity"]) for t in types}
        self.id2i  = {tid: i for i, tid in enumerate(self.ids)}

        # build edge list for diffusion + Tafel
        self._build_edge_lists(transitions, hop_at_T)

        self._kT = kB * cfg.T_K

    def _bep_fwd(self, G0, dG) -> float:
        act = max(0.0, G0 + self.cfg.alpha * dG)
        return self.cfg.nu_invs * math.exp(-act / self._kT)

    def _bep_bwd(self, G0, dG) -> float:
        act = max(0.0, G0 - (1.0 - self.cfg.alpha) * dG)
        return self.cfg.nu_invs * math.exp(-act / self._kT)

    def _build_edge_lists(self, transitions: list[dict], hop_at_T: dict):
        """Pre-build hop edges and Tafel-pair metadata."""
        # hop edges: list of (ia, ib, m_abc, k_fwd, k_bwd), inter-type only
        self.hop_edges = []
        for tr in transitions:
            a   = int(tr["type_alpha"])
            b   = int(tr["type_beta"])
            cid = int(tr.get("transition_class", tr.get("class_id", 0)))
            if a == b:
                continue
            if (a, b, cid) in hop_at_T:
                kf, kb = hop_at_T[(a, b, cid)]
            elif (b, a, cid) in hop_at_T:
                kb, kf = hop_at_T[(b, a, cid)]
            else:
                log.debug("hop edge (%d,%d,c%d) not in hop table, skipping", a, b, cid)
                continue
            m_abc = int(tr.get("multiplicity", tr.get("m_abc", 1)))
            kf *= self.cfg.k_hop_scaling
            kb *= self.cfg.k_hop_scaling
            ia = self.id2i.get(a)
            ib = self.id2i.get(b)
            if ia is None or ib is None:
                continue
            self.hop_edges.append((ia, ib, m_abc, kf, kb))

        # Tafel pairs: list of (ia, ib, m_abc, gamma_i)
        self.tafel_pairs = []
        if self.cfg.mechanism == "VHT":
            for tr in transitions:
                a   = int(tr["type_alpha"])
                b   = int(tr["type_beta"])
                m_abc = int(tr.get("multiplicity", tr.get("m_abc", 1)))
                ia = self.id2i.get(a)
                ib = self.id2i.get(b)
                if ia is None or ib is None:
                    continue
                if a not in self.dG_H2 or b not in self.dG_H2:
                    log.debug("Tafel pair (%d,%d) skipped: missing dG_H2", a, b)
                    continue
                gamma = tafel_owner(self.dG_H2, a, b)
                igamma = self.id2i[gamma]
                self.tafel_pairs.append((ia, ib, m_abc, igamma))

    def _rates_at_U(self, U: float) -> dict:
        """Return per-type BEP rate constants and Tafel rates at given U.

        U is the electrode potential vs RHE in volts (CHE convention).
        Experiment-side: eta_exp measured vs RHE at pH=0; no SHE<->RHE
        conversion is required.
        """
        cfg = self.cfg
        out: dict[str, Any] = {}

        for tid in self.ids:
            dGH  = self.dG_H.get(tid, 0.0)
            dGH2 = self.dG_H2.get(tid)
            has_h2 = (dGH2 is not None) and (cfg.mechanism in ("VH", "VHT"))

            dGV = dGH + U
            out[f"kVf_{tid}"] = self._bep_fwd(cfg.G0_V_eV, dGV)
            out[f"kVb_{tid}"] = self._bep_bwd(cfg.G0_V_eV, dGV)

            if has_h2:
                dGHey = dGH2 - dGH + U
                out[f"kHf_{tid}"] = self._bep_fwd(cfg.G0_H_eV, dGHey)
                out[f"kHb_{tid}"] = self._bep_bwd(cfg.G0_H_eV, dGHey)
                dGdes = -dGH2
                out[f"kDf_{tid}"] = self._bep_fwd(cfg.G0_des_eV, dGdes)
                out[f"kDb_{tid}"] = self._bep_bwd(cfg.G0_des_eV, dGdes)
            else:
                out[f"kHf_{tid}"] = 0.0
                out[f"kHb_{tid}"] = 0.0
                out[f"kDf_{tid}"] = 0.0
                out[f"kDb_{tid}"] = 0.0

        out["tafel_rates"] = []
        for ia, ib, m_abc, igamma in self.tafel_pairs:
            ta = self.ids[ia]
            tb = self.ids[ib]
            tg = self.ids[igamma]
            dGT = self.dG_H2[tg] - self.dG_H.get(ta, 0.0) - self.dG_H.get(tb, 0.0)
            kTf = self._bep_fwd(cfg.G0_T_eV, dGT)
            kTb = self._bep_bwd(cfg.G0_T_eV, dGT)
            out["tafel_rates"].append((ia, ib, m_abc, igamma, kTf, kTb))

        return out

    def _qssa_theta_H2(self, fH: np.ndarray, rates: dict) -> np.ndarray:
        """
        QSSA for theta_H2: valid because kDf >> all other rates.
          theta_H2[a] = (kHf[a]*theta_H[a] + r_T_owned[a]) / kDf[a]

        r_T_owned[a] = forward Tafel rate from all pairs whose product lands on a.
        Reverse Tafel contribution to theta_H2 is O(kTb/kDf) << 1, ignored.
        """
        N = self.N
        r_T_owned = np.zeros(N)

        if self.cfg.mechanism == "VHT":
            for ia, ib, m_abc, igamma, kTf, _kTb in rates["tafel_rates"]:
                rTf = m_abc * kTf * fH[ia] * fH[ib]
                r_T_owned[igamma] += rTf

        fH2 = np.zeros(N)
        for i, tid in enumerate(self.ids):
            kDf = rates[f"kDf_{tid}"]
            kHf = rates[f"kHf_{tid}"]
            if kDf > 0:
                fH2[i] = (kHf * fH[i] + r_T_owned[i]) / kDf
        return fH2

    def _residuals(self, x: np.ndarray, U: float) -> np.ndarray:
        """
        Residual vector length N (H balance only).
        x = theta_H[0..N-1].
        theta_H2 is eliminated via QSSA.
        """
        N = self.N
        fH = x

        rates = self._rates_at_U(U)
        fH2 = self._qssa_theta_H2(fH, rates)
        fS = np.maximum(1.0 - fH - fH2, 0.0)

        resH = np.zeros(N)

        for i, tid in enumerate(self.ids):
            kVf = rates[f"kVf_{tid}"]
            kVb = rates[f"kVb_{tid}"]
            kHf = rates[f"kHf_{tid}"]
            # kHb * fH2 is negligible in QSSA limit (kHb << kDf, fH2 ~ fH*kHf/kDf)

            rV = kVf * fS[i] - kVb * fH[i]
            rH_consume = kHf * fH[i]  # H* consumed by Heyrovsky -> H2*

            resH[i] += rV - rH_consume

        # Tafel: forward consumes H from both sites; reverse negligible in QSSA
        if self.cfg.mechanism == "VHT":
            for ia, ib, m_abc, _igamma, kTf, _kTb in rates["tafel_rates"]:
                is_intra = (ia == ib)
                rTf = m_abc * kTf * fH[ia] * fH[ib]
                if is_intra:
                    resH[ia] -= 2.0 * rTf
                else:
                    resH[ia] -= rTf
                    resH[ib] -= rTf

        # Diffusion (inter-type only)
        for ia, ib, m_abc, kf, kb in self.hop_edges:
            rdiff = m_abc * (kf * fH[ia] * fS[ib] - kb * fH[ib] * fS[ia])
            resH[ia] -= rdiff
            resH[ib] += rdiff

        return resH

    def _initial_guess(self, U: float) -> np.ndarray:
        """
        Single-site kinetic SS estimate (no diffusion, no Tafel).
        theta_H = kVf / (kVf + kVb + kHeff)  where kHeff = kHf*kDf/(kHb+kDf) ~ kHf.
        Returns length-N array (theta_H only).
        """
        rates = self._rates_at_U(U)
        fH = np.zeros(self.N)
        for i, tid in enumerate(self.ids):
            kVf = rates[f"kVf_{tid}"]
            kVb = rates[f"kVb_{tid}"]
            kHf = rates[f"kHf_{tid}"]
            kDf = rates[f"kDf_{tid}"]
            kHb = rates[f"kHb_{tid}"]
            kHeff = kHf * kDf / (kHb + kDf + 1e-300)
            fH[i] = kVf / (kVf + kVb + kHeff + 1e-300)
        return np.clip(fH, 1e-15, 1.0)

    def solve_steady_state(self, U: float,
                           theta0: np.ndarray | None = None) -> dict:
        """
        Solve H-balance master equations at potential U.
        x = theta_H (length N); theta_H2 computed from QSSA after solving.
        """
        N = self.N
        if theta0 is None:
            theta0 = self._initial_guess(U)
        # accept both length-N and legacy length-2N inputs
        theta0 = np.clip(theta0[:N], 1e-15, 1.0)

        lb = np.zeros(N)
        ub = np.ones(N)

        result = least_squares(
            fun=self._residuals,
            x0=theta0,
            args=(U,),
            bounds=(lb, ub),
            method="trf",
            ftol=self.cfg.solver_tol,
            xtol=self.cfg.solver_tol,
            gtol=self.cfg.solver_tol,
            max_nfev=self.cfg.solver_maxiter * N * 20,
        )

        fH = result.x
        rates = self._rates_at_U(U)
        fH2 = self._qssa_theta_H2(fH, rates)
        fS = np.maximum(1.0 - fH - fH2, 0.0)

        inf_norm = float(np.max(np.abs(result.fun)))
        # residual is in s⁻¹; 1 s⁻¹ is negligible vs typical rates of 1e3+ s⁻¹
        converged = result.success or inf_norm < 1.0

        if not converged:
            log.warning("U=%.3f V: H-balance residual = %.2e s⁻¹ (not converged)",
                        U, inf_norm)

        return {
            "U": U,
            "theta_H":  fH.tolist(),
            "theta_H2": fH2.tolist(),
            "theta_star": fS.tolist(),
            "converged": converged,
            "residual_inf_norm": inf_norm,
        }

    def j_macroscopic(self, state: dict) -> dict:
        """
        Compute per-channel current densities (mA/cm²) from a solved state.

        Convention:
          J_total = J_des = 2e × ρ × r_H₂  (two electrons per H₂ molecule)
          J_V             = e  × ρ × r_V    (one electron per Volmer event)
          J_H             = e  × ρ × r_H    (one electron per Heyrovsky event)
          J_T             = 2e × ρ × r_T    (Tafel H₂ fed by two Volmer precursors)

        Mass balance (QSSA on θ_H): J_V + J_H + J_T = J_total.
        In the Heyrovsky-dominated regime: J_V ≈ J_H ≈ J_total/2, J_T ≈ 0.
        """
        cfg = self.cfg
        N   = self.N
        U   = state["U"]
        fH  = np.array(state["theta_H"])
        fH2 = np.array(state["theta_H2"])
        fS  = np.maximum(np.array(state["theta_star"]), 0.0)

        rates = self._rates_at_U(U)

        total_m = sum(self.mults[tid] for tid in self.ids)
        if cfg.weighting == "multiplicity":
            w = np.array([self.mults[tid] / total_m for tid in self.ids])
        elif cfg.weighting == "boltzmann":
            # w_alpha proportional to m_alpha * exp(-dG_ads_H[alpha] / kT).
            # Diagnostic mode: used in conjunction with QSSA-theta_H this
            # double-counts the thermodynamics of H adsorption. Use only to
            # probe sensitivity of the answer to site-type "population".
            if not getattr(self, "_boltzmann_warned", False):
                log.warning("weighting='boltzmann': diagnostic mode, "
                            "double-counts thermo with QSSA on theta_H.")
                self._boltzmann_warned = True
            e = np.array([self.dG_H.get(tid, 0.0) for tid in self.ids])
            m = np.array([self.mults[tid] for tid in self.ids], dtype=float)
            raw = m * np.exp(-(e - e.min()) / self._kT)
            w = raw / raw.sum()
        else:
            w = np.full(N, 1.0 / N)

        rho = cfg.sites_per_cm2
        # J_total = 2e × r_H₂: two electrons per H₂ molecule produced.
        # J_V, J_H = e × r_step: one electron transferred per Volmer/Heyrovsky event.
        # Tafel transfers 0 electrons; J_T = 2e × r_T accounts for the two Volmer
        # electrons that fed the 2H* consumed by Tafel.
        # Identity: J_V + J_H + J_T = J_total  (holds by QSSA on theta_H).
        f2e = rho * 1e3 * 2.0 * _e   # 2e factor — for J_total, J_des, J_T
        f1e = rho * 1e3 * _e          # 1e factor — for J_V, J_H

        J_V   = 0.0
        J_H   = 0.0
        J_des = 0.0
        J_T   = 0.0

        for i, tid in enumerate(self.ids):
            kVf = rates[f"kVf_{tid}"]
            kVb = rates[f"kVb_{tid}"]
            kHf = rates[f"kHf_{tid}"]
            kHb = rates[f"kHb_{tid}"]
            kDf = rates[f"kDf_{tid}"]
            kDb = rates[f"kDb_{tid}"]

            rV   = kVf * fS[i] - kVb * fH[i]
            rH   = kHf * fH[i] - kHb * fH2[i]
            rDes = kDf * fH2[i] - kDb * fS[i] * cfg.p_H2_ref

            J_V   += w[i] * rV
            J_H   += w[i] * rH
            J_des += w[i] * rDes

        if cfg.mechanism == "VHT":
            for ia, ib, m_abc, igamma, kTf, kTb in rates["tafel_rates"]:
                rTf = m_abc * kTf * fH[ia] * fH[ib]
                rTb = m_abc * kTb * fH2[igamma] * fS[ia if ia != igamma else ib]
                J_T += w[igamma] * (rTf - rTb)

        return {
            "J_total_mA_cm2": f2e * J_des,   # = J_V + J_H + J_T by QSSA
            "J_V_mA_cm2":     f1e * J_V,      # 1e per Volmer event
            "J_H_mA_cm2":     f1e * J_H,      # 1e per Heyrovsky event
            "J_T_mA_cm2":     f2e * J_T,      # 2e per Tafel H₂ (via 2 Volmer precursors)
            "J_des_mA_cm2":   f2e * J_des,    # = J_total; H₂ flux × 2e
        }

    def sweep_U(self, U_grid: np.ndarray) -> dict:
        """
        Sweep U from least-negative to most-negative (small->large overpotential).
        Keeps solver on kinetically-correct low-coverage branch.
        theta_prev is length N (theta_H only, consistent with QSSA reduction).
        """
        descending = U_grid[0] < U_grid[-1]
        sweep_order = U_grid[::-1] if descending else U_grid

        results_ordered = []
        theta_prev = None  # length N: theta_H
        for U in sweep_order:
            guess_kinetic = self._initial_guess(U)
            if theta_prev is not None:
                state_warm = self.solve_steady_state(U, theta_prev)
                state_cold = self.solve_steady_state(U, guess_kinetic)
                if state_cold["residual_inf_norm"] < state_warm["residual_inf_norm"]:
                    state = state_cold
                else:
                    state = state_warm
            else:
                state = self.solve_steady_state(U, guess_kinetic)
            j = self.j_macroscopic(state)
            state.update(j)
            results_ordered.append(state)
            theta_prev = np.array(state["theta_H"])  # length N

        if descending:
            results_ordered = results_ordered[::-1]
        results = results_ordered

        J_tot = np.array([r["J_total_mA_cm2"] for r in results])
        J_V   = np.array([r["J_V_mA_cm2"]     for r in results])
        J_H   = np.array([r["J_H_mA_cm2"]     for r in results])
        J_T   = np.array([r["J_T_mA_cm2"]     for r in results])
        J_des = np.array([r["J_des_mA_cm2"]   for r in results])

        coverages = {
            f"theta_H_{self.types[i].get('type_label', str(self.ids[i]))}":
                np.array([r["theta_H"][i] for r in results])
            for i in range(self.N)
        }
        coverages.update({
            f"theta_H2_{self.types[i].get('type_label', str(self.ids[i]))}":
                np.array([r["theta_H2"][i] for r in results])
            for i in range(self.N)
        })

        return {
            "U_grid":  U_grid,
            "J_total": J_tot,
            "J_V":     J_V,
            "J_H":     J_H,
            "J_T":     J_T,
            "J_des":   J_des,
            "coverages": coverages,
            "states":  results,
        }

    def per_type_rates(self, state: dict) -> dict:
        """
        Per-type elementary rate decomposition at a solved steady state.

        Returns dict with keys indexed by type_label (str):
          r_Vf[a]        = kVf[a] * theta_star[a]           Volmer forward (H adsorption)
          r_Vb[a]        = kVb[a] * theta_H[a]              Volmer backward
          r_Hf[a]        = kHf[a] * theta_H[a]              Heyrovsky forward
          r_Hb[a]        = kHb[a] * theta_H2[a]             Heyrovsky backward
          r_des[a]       = kDf[a] * theta_H2[a]             H₂* desorption
          r_diff_out[a]  net diffusion flux leaving site a   (positive = outflow)
          r_diff_in[a]   net diffusion flux entering site a  (positive = inflow)
        All rates in s⁻¹ (per site, not per cm²).
        """
        U   = state["U"]
        fH  = np.array(state["theta_H"])
        fH2 = np.array(state["theta_H2"])
        fS  = np.maximum(np.array(state["theta_star"]), 0.0)

        rates = self._rates_at_U(U)

        r_Vf  = np.zeros(self.N)
        r_Vb  = np.zeros(self.N)
        r_Hf  = np.zeros(self.N)
        r_Hb  = np.zeros(self.N)
        r_des = np.zeros(self.N)
        # gross (one-way) hop fluxes
        r_hop_out = np.zeros(self.N)   # total H leaving this type
        r_hop_in  = np.zeros(self.N)   # total H arriving at this type

        for i, tid in enumerate(self.ids):
            kVf = rates[f"kVf_{tid}"]
            kVb = rates[f"kVb_{tid}"]
            kHf = rates[f"kHf_{tid}"]
            kHb = rates[f"kHb_{tid}"]
            kDf = rates[f"kDf_{tid}"]
            r_Vf[i]  = kVf * fS[i]
            r_Vb[i]  = kVb * fH[i]
            r_Hf[i]  = kHf * fH[i]
            r_Hb[i]  = kHb * fH2[i]
            r_des[i] = kDf * fH2[i]

        for ia, ib, m_abc, kf, kb in self.hop_edges:
            gross_fwd = m_abc * kf * fH[ia] * fS[ib]  # ia → ib
            gross_bwd = m_abc * kb * fH[ib] * fS[ia]  # ib → ia
            r_hop_out[ia] += gross_fwd   # H leaving ia via forward
            r_hop_in[ib]  += gross_fwd   # H arriving at ib via forward
            r_hop_out[ib] += gross_bwd   # H leaving ib via backward
            r_hop_in[ia]  += gross_bwd   # H arriving at ia via backward

        labels = [self.types[i].get("type_label", str(self.ids[i])) for i in range(self.N)]
        out: dict = {}
        for i, lbl in enumerate(labels):
            out[lbl] = {
                "r_Vf":      float(r_Vf[i]),
                "r_Vb":      float(r_Vb[i]),
                "r_Hf":      float(r_Hf[i]),
                "r_Hb":      float(r_Hb[i]),
                "r_des":     float(r_des[i]),
                "r_hop_out": float(r_hop_out[i]),   # gross outflow
                "r_hop_in":  float(r_hop_in[i]),    # gross inflow
                "r_diff_net": float(r_hop_out[i] - r_hop_in[i]),  # net (for balance check)
                "theta_H":   float(fH[i]),
                "theta_H2":  float(fH2[i]),
                "theta_star": float(fS[i]),
            }
        return out
