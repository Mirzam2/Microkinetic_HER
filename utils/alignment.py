"""
Kabsch superposition for comparing cluster geometries with H atoms attached.

We always align on the *backbone* atoms (Mo + S of the cluster) and report
the H position(s) in the aligned reference frame. This makes structural
fingerprints invariant under translations and rotations of the whole system.
"""
from __future__ import annotations
import numpy as np
from ase import Atoms


def kabsch_rotation(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    Return the optimal rotation matrix R such that R @ P best aligns to Q
    in least-squares sense. Both P and Q are (N, 3) and assumed centred.
    """
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R


def align_backbone(
    atoms: Atoms,
    reference: Atoms,
    backbone_symbols=("Mo", "S"),
) -> Atoms:
    """
    Translate + rotate `atoms` so that its backbone (atoms with given symbols)
    best matches `reference`'s backbone.

    Returns a new Atoms object (input is not modified).
    """
    syms_a = np.array(atoms.get_chemical_symbols())
    syms_r = np.array(reference.get_chemical_symbols())
    mask_a = np.isin(syms_a, list(backbone_symbols))
    mask_r = np.isin(syms_r, list(backbone_symbols))

    if mask_a.sum() != mask_r.sum():
        raise ValueError(
            f"Backbone size mismatch: {mask_a.sum()} vs {mask_r.sum()}"
        )

    pos_a = atoms.get_positions()
    pos_r = reference.get_positions()

    # Centre both backbones at origin
    com_a = pos_a[mask_a].mean(axis=0)
    com_r = pos_r[mask_r].mean(axis=0)

    P = pos_a[mask_a] - com_a
    Q = pos_r[mask_r] - com_r

    # Note: backbone atom ordering must match between atoms and reference.
    # Since we always derive H-attached structures from the same reference
    # cluster (with H appended at the end), this is guaranteed.
    R = kabsch_rotation(P, Q)

    new_pos = (pos_a - com_a) @ R.T + com_r
    aligned = atoms.copy()
    aligned.set_positions(new_pos)
    return aligned


def h_position_in_cluster_frame(
    atoms: Atoms, reference: Atoms, h_index: int = -1
) -> np.ndarray:
    """
    Align `atoms` to `reference` on the backbone, then return the H position
    in the reference frame. Used for structural fingerprinting of minima.
    """
    aligned = align_backbone(atoms, reference)
    return aligned.get_positions()[h_index].copy()


def backbone_rmsd(atoms: Atoms, reference: Atoms,
                  backbone_symbols=("Mo", "S")) -> float:
    """Return RMSD of backbone atoms after optimal alignment."""
    aligned = align_backbone(atoms, reference, backbone_symbols)
    syms = np.array(aligned.get_chemical_symbols())
    mask = np.isin(syms, list(backbone_symbols))
    delta = aligned.get_positions()[mask] - reference.get_positions()[mask]
    return float(np.sqrt((delta ** 2).sum(axis=1).mean()))
