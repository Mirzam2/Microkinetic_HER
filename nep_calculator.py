"""
Thin wrapper around calorine's NEP calculator.

Centralised here so that switching CPU<->GPU or upgrading calorine
only requires changes in one place.
"""
from __future__ import annotations
from pathlib import Path
import logging

log = logging.getLogger(__name__)


def make_calculator(potential_file: str | Path, device: str = "cpu"):
    """
    Build an ASE-compatible NEP calculator.

    Parameters
    ----------
    potential_file
        Path to the trained NEP potential (e.g. nep.txt).
    device
        'cpu' (recommended for small clusters) or 'gpu'.

    Returns
    -------
    ASE calculator instance with energy/force/stress support.
    """
    pot = Path(potential_file).expanduser().resolve()
    if not pot.is_file():
        raise FileNotFoundError(f"NEP potential not found: {pot}")

    if device == "cpu":
        try:
            from calorine.calculators import CPUNEP
        except ImportError as e:
            raise ImportError(
                "calorine is required. Install with: pip install calorine"
            ) from e
        log.info("Using CPUNEP with potential %s", pot)
        return CPUNEP(str(pot))

    elif device == "gpu":
        # GPUNEP shells out to GPUMD; only worth it for ~100+ atoms.
        try:
            from calorine.calculators import GPUNEP
        except ImportError as e:
            raise ImportError(
                "calorine GPUNEP requires gpumd executable in PATH"
            ) from e
        log.info("Using GPUNEP with potential %s", pot)
        return GPUNEP(str(pot))

    else:
        raise ValueError(f"Unknown device: {device!r}")


def attach_calculator(atoms, potential_file, device="cpu"):
    """Attach a fresh NEP calculator to an ASE Atoms object and return it."""
    atoms.calc = make_calculator(potential_file, device=device)
    return atoms
