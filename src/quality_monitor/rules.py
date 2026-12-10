"""Run rules on a control chart.

Each rule takes the lots' distances from the centre line in sigmas (``z``, in time order) and returns one
True/False per lot, True on the lot that completes the pattern. Three rules, kept deliberately few:

``beyond_limit``     one point beyond 3 sigma
``two_of_three``     two of three consecutive points beyond 2 sigma, on the same side
``run_same_side``    eight points in a row on the same side of the centre line

``side`` is ``"upper"`` (a rise in the defect rate), ``"lower"`` (a fall) or ``"both"``.
"""

from __future__ import annotations

import numpy as np

SIDES = ("upper", "lower", "both")


def _signed(z, side: str) -> list[np.ndarray]:
    if side not in SIDES:
        raise ValueError(f"side must be one of {', '.join(SIDES)}")
    z = np.asarray(z, dtype=float)
    return [z] if side == "upper" else [-z] if side == "lower" else [z, -z]


def beyond_limit(z, limit: float = 3.0, side: str = "upper") -> np.ndarray:
    """One point more than ``limit`` sigmas from the centre line."""
    return np.logical_or.reduce([v > limit for v in _signed(z, side)])


def two_of_three(z, limit: float = 2.0, side: str = "upper") -> np.ndarray:
    """Two of three consecutive points more than ``limit`` sigmas out on the same side.

    Flagged on the second such point: it is beyond the limit itself and so is one of the two points before it.
    """
    flags = []
    for v in _signed(z, side):
        out = v > limit
        before = np.zeros(len(v), dtype=bool)
        before[1:] |= out[:-1]
        before[2:] |= out[:-2]
        flags.append(out & before)
    return np.logical_or.reduce(flags)


def run_same_side(z, length: int = 8, side: str = "upper") -> np.ndarray:
    """``length`` points in a row strictly on the same side of the centre line. Flagged from the last of them on."""
    if length < 1:
        raise ValueError("the run length must be at least 1")
    flags = []
    for v in _signed(z, side):
        run, out = 0, np.zeros(len(v), dtype=bool)
        for i, value in enumerate(v):
            run = run + 1 if value > 0 else 0
            out[i] = run >= length
        flags.append(out)
    return np.logical_or.reduce(flags)
