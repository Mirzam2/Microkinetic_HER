"""
Symmetry utilities for cluster-based H diffusion pipeline.

Provides:
  1. ConvexHull-based endohedral filter — replaces the sphere-distance
     heuristic with a geometrically exact interior test.
  2. Point-group orbit expansion — given a newly discovered H site, find
     all symmetry-equivalent positions so the type gets the correct
     multiplicity instead of the conservative default of 1.

Dependencies: scipy (ConvexHull), spglib (optional, for symops).
Both are standard in scientific Python; graceful fallbacks if missing.
"""
from __future__ import annotations
import logging
import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ConvexHull filter
# ---------------------------------------------------------------------------

def build_hull(atoms, backbone_symbols=("Mo", "S")):
    """
    Build and return a scipy ConvexHull from backbone atom positions.

    Parameters
    ----------
    atoms : ASE Atoms
        Cluster (bare or with H — H is ignored if not in backbone_symbols).
    backbone_symbols : tuple of str
        Element symbols used to construct the hull.

    Returns
    -------
    scipy.spatial.ConvexHull
    """
    from scipy.spatial import ConvexHull

    syms = np.array(atoms.get_chemical_symbols())
    pos = atoms.get_positions()
    mask = np.isin(syms, backbone_symbols)
    pts = pos[mask]
    if len(pts) < 4:
        raise ValueError(
            f"Need ≥4 backbone atoms for ConvexHull, got {len(pts)}"
        )
    return ConvexHull(pts)


def is_inside_hull(point: np.ndarray, hull, margin: float = 0.5) -> bool:
    """
    Return True if *point* is inside the ConvexHull (with margin in Å).

    scipy ConvexHull stores equations as rows [n | d] where n·x + d ≤ 0
    for interior points.  A positive margin relaxes the test: we consider
    a point 'inside' only if it is at least margin inside every face plane.
    Use margin=0 for a strict (surface-inclusive) interior test.

    Parameters
    ----------
    margin : float
        Positive → only flag as 'inside' if clearly interior (recommended
        0.5 Å to avoid false-dropping near-surface H starts).
        Zero → strict interior (surface counted as inside).
        Negative → expand hull by |margin| before testing.
    """
    vals = hull.equations @ np.append(point, 1.0)
    return bool(np.all(vals <= -margin))


# ---------------------------------------------------------------------------
# Point-group symmetry operations
# ---------------------------------------------------------------------------

def get_cluster_symops(atoms, symprec: float = 0.15) -> list[np.ndarray]:
    """
    Return the point-group symmetry operations of a cluster as a list of
    3×3 Cartesian rotation matrices.

    Uses spglib to detect symmetry.  Falls back to [eye(3)] (identity only)
    if spglib is not installed or symmetry detection fails — in that case
    orbit expansion will return only the original position (multiplicity=1),
    which is the same conservative behaviour as before.

    Parameters
    ----------
    atoms : ASE Atoms
        Cluster in a vacuum box with PBC=True.
    symprec : float
        Position tolerance in Å for symmetry detection.  0.1–0.2 Å is
        appropriate for NEP-relaxed geometries (NEP noise < symprec).

    Returns
    -------
    List of 3×3 ndarray (Cartesian rotation matrices).
    Each R is applied as:  h_new = R @ (h_old − center) + center
    """
    try:
        import spglib
    except ImportError:
        log.warning("spglib not installed — orbit expansion disabled (pip install spglib)")
        return [np.eye(3)]

    cell = np.array(atoms.get_cell())
    scaled = atoms.get_scaled_positions()
    numbers = atoms.get_atomic_numbers()

    sym = spglib.get_symmetry((cell, scaled, numbers), symprec=symprec)
    if sym is None:
        log.warning("spglib symmetry detection failed (symprec=%.2f Å) — "
                    "using identity only", symprec)
        return [np.eye(3)]

    # Convert fractional rotation matrices to Cartesian.
    # If A = cell.T (columns = lattice vectors), then
    # R_cart = A @ R_frac @ A^{-1}
    A = cell.T
    A_inv = np.linalg.inv(A)

    ops: list[np.ndarray] = []
    seen: set[tuple] = set()
    for R_frac in sym["rotations"]:
        R_cart = A @ R_frac.astype(float) @ A_inv
        key = tuple(np.round(R_cart, 4).ravel())
        if key not in seen:
            seen.add(key)
            ops.append(R_cart)

    log.info("Detected %d symmetry operations (symprec=%.2f Å)", len(ops), symprec)
    return ops


# ---------------------------------------------------------------------------
# Orbit expansion
# ---------------------------------------------------------------------------

def expand_h_orbit(
    h_pos: np.ndarray,
    cluster_center: np.ndarray,
    symops: list[np.ndarray],
    tol: float = 0.3,
) -> list[np.ndarray]:
    """
    Apply all point-group operations to h_pos and return the list of unique
    symmetry-equivalent positions (the orbit of h_pos).

    Parameters
    ----------
    h_pos : ndarray (3,)
        H position in Cartesian coordinates.
    cluster_center : ndarray (3,)
        Centre of mass of backbone atoms — the rotation pivot.
    symops : list of ndarray (3,3)
        From get_cluster_symops().
    tol : float
        Distance threshold (Å) for deduplication of equivalent positions.

    Returns
    -------
    List of unique Cartesian positions (includes h_pos itself as first entry).
    """
    h_c = h_pos - cluster_center
    unique: list[np.ndarray] = [h_pos.copy()]
    for R in symops:
        candidate = R @ h_c + cluster_center
        if not any(np.linalg.norm(candidate - u) < tol for u in unique):
            unique.append(candidate)
    return unique
