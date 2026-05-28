#!/usr/bin/env python3
"""
Step 4: Vibrational analysis -> Vineyard prefactor -> harmonic TST rates.

For each minimum and each saddle:
  - Compute Hessian by central finite differences of forces.
  - Mass-weight, diagonalise, extract frequencies.
  - Identify and drop the 6 zero modes (3 translation + 3 rotation
    of the isolated cluster) by an absolute-frequency cutoff.
  - Sanity check: 0 imaginary modes in minima, exactly 1 in saddles.

Vineyard prefactor (for forward jump i -> saddle):
            prod_k  nu_k^min(i)
   nu_0 =  ----------------------------
            prod_l  nu_l^saddle (real)

  ( the imaginary mode at the saddle is excluded; both products
    are over real, non-zero frequencies after zero-mode removal. )

Rate:
   k_ij(T) = nu_0 * exp(-E_a^fwd / kT)

Output:
  results/vibs/min_<k>.npz             (frequencies + Hessian for each min)
  results/vibs/saddle_<i>_<j>.npz      (same for each converged saddle)
  results/vibs/rates.csv               (master table)
  results/vibs/summary.json
"""
from __future__ import annotations
import logging
from pathlib import Path
import sys

import numpy as np
from ase import Atoms, units
from ase.io import read

sys.path.insert(0, str(Path(__file__).parent))
from nep_calculator import attach_calculator
from utils.io_helpers import (
    setup_logging, load_config, dump_json, load_json, ensure_dir
)

log = logging.getLogger("vibrations")

# --- Frequency conversion -----------------------------------------------------
# Mass-weighted Hessian eigenvalues come out in eV / (Å² * amu).
#   omega² [rad²/s²]  = eig * (eV->J) / (amu->kg) * 1e20  (1/Å² -> 1/m²)
#   nu_tilde [cm^-1]  = omega / (2π c)   with c in cm/s
# Numerically this is ~521.47, but we compute it from ase.units for safety.
_FREQ_INVCM_FACTOR = (
    np.sqrt(units._e / units._amu) * 1e10        # sqrt(eig) -> rad/s
    / (2 * np.pi * units._c * 100.0)              # rad/s -> cm^-1
)


def hessian_finite_difference(
    atoms: Atoms, potential_file: str, device: str, delta: float
) -> np.ndarray:
    """
    Central-difference Hessian, returning a (3N, 3N) matrix in eV/Å².
    """
    n = len(atoms)
    dim = 3 * n
    H = np.zeros((dim, dim))

    # Attach calculator once; we'll move atoms manually.
    attach_calculator(atoms, potential_file, device)
    pos0 = atoms.get_positions().copy()

    for a in range(n):
        for c in range(3):
            # +delta
            pos = pos0.copy()
            pos[a, c] += delta
            atoms.set_positions(pos)
            f_plus = atoms.get_forces().reshape(-1)

            # -delta
            pos = pos0.copy()
            pos[a, c] -= delta
            atoms.set_positions(pos)
            f_minus = atoms.get_forces().reshape(-1)

            # F = -dE/dx, so d²E/(dx_i dx_j) = -dF_j/dx_i
            row = -(f_plus - f_minus) / (2.0 * delta)
            H[3 * a + c, :] = row

    # Restore original positions
    atoms.set_positions(pos0)

    # Symmetrise (cancels FD noise)
    H = 0.5 * (H + H.T)
    return H


def frequencies_from_hessian(H: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """
    Diagonalise mass-weighted Hessian, return frequencies in cm^-1.

    Imaginary frequencies are returned as negative real numbers
    (sign convention: positive = stable, negative = imaginary/unstable).
    """
    n = len(masses)
    # Build mass matrix (3N) replicating each mass 3 times
    m = np.repeat(masses, 3)
    # M^{-1/2} H M^{-1/2}
    inv_sqrt_m = 1.0 / np.sqrt(m)
    Hmw = H * inv_sqrt_m[:, None] * inv_sqrt_m[None, :]
    eigvals = np.linalg.eigvalsh(Hmw)
    # eigvals in eV/(Å² * amu). Convert to cm^-1 with sign for imaginary modes.
    freqs = np.where(
        eigvals >= 0.0,
        _FREQ_INVCM_FACTOR * np.sqrt(np.abs(eigvals)),
        -_FREQ_INVCM_FACTOR * np.sqrt(np.abs(eigvals)),
    )
    # Sort ascending: most-negative (imag) first, then small (zero), then real
    return np.sort(freqs)


def classify_modes(freqs: np.ndarray,
                   expected_zero_modes: int = 6,
                   imag_threshold_cm: float = 30.0,
                   zero_threshold_cm: float = 50.0):
    """
    Split frequencies into (imaginary, zero, real_positive) by physical
    thresholds, NOT by count.

    Reasoning: a configuration that we *thought* was a minimum may turn out
    to have multiple imaginary modes (NEP optimisation got stuck on a soft
    saddle, or dedup grouped distinct sites). A count-based "drop 6 smallest
    by |freq|" would silently swallow imaginary modes into the "zero" bin
    and produce garbage prefactors. Threshold-based classification fails
    loudly instead.

    Convention (from frequencies_from_hessian):
      - genuinely imaginary modes: large negative numbers (e.g. -200 cm^-1)
      - translation/rotation:      both signs, |freq| < ~few cm^-1
      - real vibrations:           large positive (typical: 100-3000 cm^-1)

    A mode with freq < -imag_threshold_cm is genuinely imaginary.
    A mode with -imag_threshold_cm <= freq <= zero_threshold_cm is "zero".
    Everything else (freq > zero_threshold_cm) is real.
    """
    n = len(freqs)
    imag_mask = freqs < -imag_threshold_cm
    real_mask = freqs > zero_threshold_cm
    zero_mask = ~(imag_mask | real_mask)

    imag = freqs[imag_mask]
    zero = freqs[zero_mask]
    real_pos = freqs[real_mask]

    # Sanity: real-mode count must be (3N - n_imag - n_zero).
    # If n_zero != expected_zero_modes, the configuration is not a clean
    # minimum/saddle on the NEP surface, and the Vineyard prefactor will
    # be unreliable.
    return {
        "imag": np.sort(imag),
        "zero": np.sort(zero),
        "real_pos": np.sort(real_pos),
        "n_imag": int(imag_mask.sum()),
        "n_zero": int(zero_mask.sum()),
        "n_real": int(real_mask.sum()),
        "zero_count_ok": int(zero_mask.sum()) == expected_zero_modes,
        "lowest_real_cm": float(real_pos.min()) if len(real_pos) else None,
        "largest_zero_magnitude_cm": float(np.max(np.abs(zero)))
            if len(zero) else 0.0,
    }


def vineyard_prefactor(min_freqs: np.ndarray,
                       saddle_freqs: np.ndarray,
                       expected_zero_modes: int = 6,
                       imag_threshold_cm: float = 30.0,
                       zero_threshold_cm: float = 50.0):
    """
    Compute Vineyard prefactor in s^-1.

    nu_0 = ( prod nu_i^min  real_positive ) /
           ( prod nu_j^saddle real_positive )

    Returns (nu0_invs_or_None, diagnostics_dict).
    nu0 is None if minimum has any imag modes, or if saddle has != 1
    imag mode, or if zero-mode counts are off. The caller can decide
    whether to skip the pair or use a fallback prefactor.
    """
    min_class = classify_modes(min_freqs, expected_zero_modes,
                               imag_threshold_cm, zero_threshold_cm)
    sad_class = classify_modes(saddle_freqs, expected_zero_modes,
                               imag_threshold_cm, zero_threshold_cm)

    diagnostics = {
        "min_n_imag": min_class["n_imag"],
        "min_n_zero": min_class["n_zero"],
        "min_n_real": min_class["n_real"],
        "min_lowest_real_cm": min_class["lowest_real_cm"],
        "saddle_n_imag": sad_class["n_imag"],
        "saddle_n_zero": sad_class["n_zero"],
        "saddle_n_real": sad_class["n_real"],
        "saddle_lowest_real_cm": sad_class["lowest_real_cm"],
        "saddle_imag_freq_cm": float(sad_class["imag"][-1])
            if len(sad_class["imag"]) else None,
        "issues": [],
    }

    if min_class["n_imag"] > 0:
        diagnostics["issues"].append(
            f"MIN_HAS_{min_class['n_imag']}_IMAG"
        )
    if not min_class["zero_count_ok"]:
        diagnostics["issues"].append(
            f"MIN_ZERO_MODES={min_class['n_zero']}_EXPECTED_{expected_zero_modes}"
        )
    if sad_class["n_imag"] != 1:
        diagnostics["issues"].append(
            f"SADDLE_HAS_{sad_class['n_imag']}_IMAG"
        )
    if not sad_class["zero_count_ok"]:
        diagnostics["issues"].append(
            f"SADDLE_ZERO_MODES={sad_class['n_zero']}_EXPECTED_{expected_zero_modes}"
        )

    if diagnostics["issues"]:
        return None, diagnostics

    # cm^-1 -> s^-1: nu [s^-1] = c [cm/s] * nu_tilde [cm^-1]
    C = 2.99792458e10
    log_num = np.sum(np.log(min_class["real_pos"] * C))
    log_den = np.sum(np.log(sad_class["real_pos"] * C))
    nu0 = float(np.exp(log_num - log_den))

    # Sanity bound: TST cap is kT/h ~ 6e12 at 300K. A real prefactor
    # is in 10^11 - 10^14 range. Anything outside means something is
    # numerically bad even if mode counts looked OK.
    if not (1e10 < nu0 < 1e15):
        diagnostics["issues"].append(f"NU0_OUT_OF_RANGE_{nu0:.2e}")
        return None, diagnostics

    return nu0, diagnostics


def zpe_from_freqs_cm(freqs_cm: np.ndarray,
                      imag_threshold_cm: float = 30.0,
                      zero_threshold_cm: float = 50.0) -> float:
    """Zero-point energy in eV from frequencies in cm^-1.

    Sums hv/2 over real positive modes (filters imag + zero modes via the
    same thresholds used elsewhere in this module so the count matches the
    Vineyard prefactor logic).
    """
    real_pos = freqs_cm[freqs_cm > zero_threshold_cm]
    # h*c in eV*cm = 1.23984e-4 eV*cm
    hc_eV_cm = 1.2398419843320e-4
    return float(0.5 * hc_eV_cm * real_pos.sum())


def rate_from_TST(nu0_invs: float, Ea_eV: float, T: float) -> float:
    """k = nu0 * exp(-Ea / kT)"""
    kT = units.kB * T
    return float(nu0_invs * np.exp(-Ea_eV / kT))


# ---------------------------------------------------------------------------
def analyse_geometry(atoms: Atoms, label: str, expected_imag: int,
                     cfg: dict, out_dir: Path):
    """Compute Hessian + frequencies for one geometry; cache to disk."""
    cache = out_dir / f"{label}.npz"
    if cache.is_file():
        data = np.load(cache)
        return data["freqs"], data["hessian"]

    log.info("Computing Hessian for %s", label)
    H = hessian_finite_difference(
        atoms.copy(), cfg["nep"]["potential_file"], cfg["nep"]["device"],
        cfg["vibrations"]["delta"],
    )
    masses = atoms.get_masses()
    freqs = frequencies_from_hessian(H, masses)

    cls = classify_modes(
        freqs,
        expected_zero_modes=cfg["vibrations"]["n_zero_modes"],
        imag_threshold_cm=cfg["vibrations"]["imag_threshold_cm"],
        zero_threshold_cm=cfg["vibrations"]["zero_threshold_cm"],
    )

    if cls["n_imag"] != expected_imag:
        log.warning(
            "%s: expected %d imag modes, found %d. "
            "Lowest 8 freqs (cm^-1): %s",
            label, expected_imag, cls["n_imag"],
            np.round(freqs[:8], 1).tolist()
        )
    if not cls["zero_count_ok"]:
        log.warning(
            "%s: found %d zero modes (expected %d). "
            "Largest 'zero' magnitude: %.1f cm^-1",
            label, cls["n_zero"],
            cfg["vibrations"]["n_zero_modes"],
            cls["largest_zero_magnitude_cm"]
        )

    np.savez(cache, freqs=freqs, hessian=H,
             n_imag=cls["n_imag"], n_zero=cls["n_zero"],
             n_real=cls["n_real"])
    return freqs, H


# ---------------------------------------------------------------------------
def main():
    cfg = load_config()
    setup_logging(cfg["io"]["log_level"])

    res = Path(cfg["io"]["results_dir"])
    elem_neb_dir = res / "elementary_neb"
    types_file = res / "elementary" / "all_types.json"
    out_dir = ensure_dir(res / "vibs")

    if not types_file.is_file():
        log.error("Missing %s. Run 035_decompose_paths.py first.", types_file)
        return
    if not (elem_neb_dir / "index.json").is_file():
        log.error("Missing elementary NEB index. Run 037_neb_elementary.py first.")
        return

    types_data = load_json(types_file)
    types = types_data["types"]
    n_types = len(types)
    log.info("Loaded %d types (originals + discovered)", n_types)

    n_zero = cfg["vibrations"]["n_zero_modes"]
    imag_thr = cfg["vibrations"]["imag_threshold_cm"]
    zero_thr = cfg["vibrations"]["zero_threshold_cm"]
    min_barrier_eV = cfg["vibrations"].get("min_accepted_barrier_eV", 0.05)
    max_barrier_eV = cfg["vibrations"].get("max_accepted_barrier_eV", 4.0)

    # ------ Hessian for each type representative ------
    # One Hessian per type, not per orbit member - they are symmetry-
    # equivalent and have identical frequencies.
    type_freqs: dict[int, np.ndarray] = {}
    rep_atoms: dict[int, Atoms] = {}
    rep_dir_orig = res / "orbits" / "representatives"

    for t in types:
        if "discovered_from" not in t:
            xyz = rep_dir_orig / f"site_type_{t['type_id']:02d}.xyz"
            if xyz.is_file():
                rep_atoms[t["type_id"]] = read(xyz)

    # Discovered types: get geometry from segment endpoints
    seg_data = load_json(res / "elementary" / "segments.json")
    for seg in seg_data["segments"]:
        for which, type_key in (("start", "type_alpha"),
                                ("end", "type_beta")):
            tid = seg.get(type_key)
            if tid is None or tid in rep_atoms:
                continue
            xyz_path = seg.get(f"endpoint_{which}_xyz")
            if xyz_path and Path(xyz_path).is_file():
                rep_atoms[tid] = read(xyz_path)

    log.info("Have representative geometries for %d / %d types",
             len(rep_atoms), n_types)

    # ------ Bare-cluster Hessian (required for explicit corrections mode) ------
    # Computed here for every run regardless of corrections.mode so that the
    # cache is present whenever the user wants to switch modes. Cheap relative
    # to the saddle Hessians.
    bare_xyz = res / "minima" / "reference_bare.xyz"
    type_zpe: dict[int, float] = {}
    if bare_xyz.is_file():
        bare_atoms = read(bare_xyz)
        f_bare, _ = analyse_geometry(
            bare_atoms, "bare_cluster",
            expected_imag=0, cfg=cfg, out_dir=out_dir,
        )
        zpe_bare = zpe_from_freqs_cm(
            f_bare, imag_thr, zero_thr,
        )
        np.savez(out_dir / "bare_cluster.npz",
                 freqs=f_bare, zpe_eV=zpe_bare)
        log.info("Bare-cluster ZPE = %.4f eV (from %s)",
                 zpe_bare, bare_xyz)
    else:
        log.warning("reference_bare.xyz not found at %s; "
                    "explicit corrections mode in step 8 will fail.", bare_xyz)

    for tid in sorted(rep_atoms):
        f, _ = analyse_geometry(
            rep_atoms[tid], f"type_{tid:02d}",
            expected_imag=0, cfg=cfg, out_dir=out_dir,
        )
        type_freqs[tid] = f
        type_zpe[tid] = zpe_from_freqs_cm(f, imag_thr, zero_thr)

    # ------ Hessians for cluster+H2 per type (explicit-mode corrections) ------
    # Each results/h2_minima/type_<label>_h2.xyz is a relaxed H2* config.
    # Computing here ensures ZPE is available for both manual and explicit modes.
    h2_min_dir = res / "h2_minima"
    type_h2_zpe: dict[int, float] = {}
    if h2_min_dir.is_dir():
        # Map type_id -> type_label so we can find type_<label>_h2.xyz files
        label_by_tid = {int(t["type_id"]): str(t["type_label"]) for t in types}
        for tid, label in label_by_tid.items():
            xyz = h2_min_dir / f"type_{label}_h2.xyz"
            if not xyz.is_file():
                continue
            try:
                atoms_h2 = read(xyz)
            except Exception as exc:
                log.warning("Failed to read %s: %s", xyz, exc)
                continue
            f_h2, _ = analyse_geometry(
                atoms_h2, f"type_{tid:02d}_h2",
                expected_imag=0, cfg=cfg, out_dir=out_dir,
            )
            type_h2_zpe[tid] = zpe_from_freqs_cm(f_h2, imag_thr, zero_thr)
        if type_h2_zpe:
            log.info("Computed ZPE(cluster+H2) for %d types", len(type_h2_zpe))

    # ------ Hessian for each elementary saddle ------
    elem_index = load_json(elem_neb_dir / "index.json")
    rates_rows = ["seg_id,type_alpha,type_beta,multiplicity,"
                  "Ea_fwd_eV,Ea_bwd_eV,nu0_fwd_invs,nu0_bwd_invs," +
                  ",".join([f"k_fwd_T{T}"
                            for T in cfg["analysis"]["temperatures"]]) +
                  "," +
                  ",".join([f"k_bwd_T{T}"
                            for T in cfg["analysis"]["temperatures"]]) +
                  ",flags"]

    detailed = []
    n_skipped_barrier = 0
    n_skipped_vibrations = 0

    for s in elem_index["summaries"]:
        if "barrier_forward_eV" not in s or "EXCEPTION" in s.get("flags", []):
            continue

        seg = s.get("segment", {})
        seg_id = seg.get("segment_id") or s.get("pair")
        type_a = seg.get("type_alpha")
        type_b = seg.get("type_beta")

        if type_a is None or type_b is None:
            log.warning("[%s] missing type assignment, skipping", seg_id)
            continue

        Ea_fwd = s["barrier_forward_eV"]
        Ea_bwd = s["barrier_backward_eV"]

        if Ea_fwd < min_barrier_eV or Ea_bwd < min_barrier_eV:
            log.info("[%s] skip: barrier too low (fwd=%.3f, bwd=%.3f)",
                     seg_id, Ea_fwd, Ea_bwd)
            n_skipped_barrier += 1
            continue
        if Ea_fwd > max_barrier_eV or Ea_bwd > max_barrier_eV:
            log.info("[%s] skip: barrier too high (fwd=%.3f, bwd=%.3f)",
                     seg_id, Ea_fwd, Ea_bwd)
            n_skipped_barrier += 1
            continue

        saddle_xyz = elem_neb_dir / seg_id / "saddle.xyz"
        if not saddle_xyz.is_file():
            log.warning("Missing saddle for %s", seg_id)
            continue
        sad = read(saddle_xyz)
        f_sad, _ = analyse_geometry(
            sad, f"saddle_{seg_id}",
            expected_imag=1, cfg=cfg, out_dir=out_dir,
        )

        if type_a not in type_freqs or type_b not in type_freqs:
            log.warning("[%s] missing type frequencies for %d or %d",
                        seg_id, type_a, type_b)
            continue

        nu0_fwd, diag_fwd = vineyard_prefactor(
            type_freqs[type_a], f_sad, n_zero, imag_thr, zero_thr,
        )
        nu0_bwd, diag_bwd = vineyard_prefactor(
            type_freqs[type_b], f_sad, n_zero, imag_thr, zero_thr,
        )

        flags = list(s.get("flags", []))
        if nu0_fwd is None or nu0_bwd is None:
            issues = list(set(diag_fwd["issues"] + diag_bwd["issues"]))
            log.info("[%s] skip rate calc: %s", seg_id, issues)
            flags.extend(issues)
            n_skipped_vibrations += 1
            detailed.append({
                "segment_id": seg_id,
                "type_alpha": type_a, "type_beta": type_b,
                "multiplicity": seg.get("multiplicity"),
                "Ea_fwd_eV": Ea_fwd, "Ea_bwd_eV": Ea_bwd,
                "nu0_fwd_invs": None, "nu0_bwd_invs": None,
                "k_fwd_per_T": {T: None
                                for T in cfg["analysis"]["temperatures"]},
                "k_bwd_per_T": {T: None
                                for T in cfg["analysis"]["temperatures"]},
                "flags": flags,
                "diagnostics_fwd": diag_fwd,
                "diagnostics_bwd": diag_bwd,
            })
            continue

        k_fwd = [rate_from_TST(nu0_fwd, Ea_fwd, T)
                 for T in cfg["analysis"]["temperatures"]]
        k_bwd = [rate_from_TST(nu0_bwd, Ea_bwd, T)
                 for T in cfg["analysis"]["temperatures"]]

        mult = seg.get("multiplicity") or 1
        rates_rows.append(",".join([
            seg_id, str(type_a), str(type_b), str(mult),
            f"{Ea_fwd:.4f}", f"{Ea_bwd:.4f}",
            f"{nu0_fwd:.4e}", f"{nu0_bwd:.4e}",
            *[f"{x:.4e}" for x in k_fwd],
            *[f"{x:.4e}" for x in k_bwd],
            ";".join(flags) if flags else "OK",
        ]))

        detailed.append({
            "segment_id": seg_id,
            "type_alpha": type_a, "type_beta": type_b,
            "multiplicity": mult,
            "Ea_fwd_eV": Ea_fwd, "Ea_bwd_eV": Ea_bwd,
            "nu0_fwd_invs": nu0_fwd, "nu0_bwd_invs": nu0_bwd,
            "imag_freq_at_saddle_cm": diag_fwd["saddle_imag_freq_cm"],
            "k_fwd_per_T": dict(zip(cfg["analysis"]["temperatures"], k_fwd)),
            "k_bwd_per_T": dict(zip(cfg["analysis"]["temperatures"], k_bwd)),
            "flags": flags,
        })

    log.info("Processing complete: %d skipped on barrier filter, "
             "%d on vibration sanity, %d valid",
             n_skipped_barrier, n_skipped_vibrations,
             sum(1 for d in detailed if d["nu0_fwd_invs"] is not None))

    (out_dir / "rates.csv").write_text("\n".join(rates_rows))
    dump_json({
        "n_types": n_types,
        "n_segments_processed": len(detailed),
        "n_skipped_barrier": n_skipped_barrier,
        "n_skipped_vibrations": n_skipped_vibrations,
        "temperatures_K": cfg["analysis"]["temperatures"],
        "type_zpe_eV":    {str(tid): v for tid, v in type_zpe.items()},
        "type_h2_zpe_eV": {str(tid): v for tid, v in type_h2_zpe.items()},
        "transitions": detailed,
    }, out_dir / "summary.json")

    log.info("Wrote %s and %s",
             out_dir / "rates.csv", out_dir / "summary.json")


if __name__ == "__main__":
    main()
