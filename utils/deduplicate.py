"""
Group converged H-on-cluster geometries into symmetry-inequivalent minima.

Two-stage filter:
  1) Bin by energy (cheap; handles trivially identical minima).
  2) Within each energy bin, compare H positions in cluster frame after
     Kabsch alignment of the backbone. RMSD < tolerance -> same minimum.

Note: this gives *NEP-equivalent* minima. With higher-symmetry potentials
(or stricter tolerances) crystallographically equivalent sites will merge;
in low-symmetry clusters they won't, which is what we want for diffusion.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ase import Atoms

from utils.alignment import h_position_in_cluster_frame


@dataclass
class MinimumRecord:
    """A unique minimum after dedup."""
    atoms: Atoms                 # representative geometry
    energy: float                # NEP energy [eV]
    h_position: np.ndarray       # H position in cluster frame [Å]
    multiplicity: int            # number of starting points that landed here
    members: list                # indices of starting points that mapped here


def deduplicate_minima(
    relaxed: list[Atoms],
    energies: list[float],
    reference_cluster: Atoms,
    e_tol: float = 0.002,
    rmsd_tol: float = 0.15,
) -> list[MinimumRecord]:
    """
    Parameters
    ----------
    relaxed
        List of relaxed Atoms objects (each = bare cluster + 1 H at the end).
    energies
        Total NEP energies for each relaxed structure, same order.
    reference_cluster
        The bare relaxed cluster (used as alignment reference).
    e_tol, rmsd_tol
        Merge tolerances.

    Returns
    -------
    List of MinimumRecord, sorted by energy ascending.
    """
    n = len(relaxed)
    if n == 0:
        return []
    if len(energies) != n:
        raise ValueError("energies and relaxed length mismatch")

    # Pre-compute H positions in cluster frame
    h_positions = np.array([
        h_position_in_cluster_frame(at, reference_cluster) for at in relaxed
    ])
    energies = np.asarray(energies)

    # Sort by energy so that "earliest" representative is the lowest one
    order = np.argsort(energies)

    assigned = -np.ones(n, dtype=int)   # group id per starting point
    groups: list[list[int]] = []

    for idx in order:
        if assigned[idx] != -1:
            continue
        # Open new group with this minimum as representative
        gid = len(groups)
        groups.append([idx])
        assigned[idx] = gid

        # Look at all unassigned points with similar energy
        for jdx in order:
            if assigned[jdx] != -1:
                continue
            if abs(energies[jdx] - energies[idx]) > e_tol:
                # Energies sorted, but we haven't pruned -- still scan all,
                # because energy bins of width e_tol can overlap.
                continue
            d = np.linalg.norm(h_positions[jdx] - h_positions[idx])
            if d < rmsd_tol:
                assigned[jdx] = gid
                groups[gid].append(jdx)

    # Build records: representative is the lowest-energy member of each group.
    records: list[MinimumRecord] = []
    for gid, members in enumerate(groups):
        rep = members[int(np.argmin(energies[members]))]
        records.append(MinimumRecord(
            atoms=relaxed[rep].copy(),
            energy=float(energies[rep]),
            h_position=h_positions[rep].copy(),
            multiplicity=len(members),
            members=list(members),
        ))

    records.sort(key=lambda r: r.energy)
    return records
