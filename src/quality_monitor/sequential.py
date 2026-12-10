"""CUSUM and EWMA on standardized defect rates.

A control chart looks at one lot at a time, so a shift that is small next to the lot-to-lot noise can sit under the
limit for a long while. These two add the lots up. Both take ``z``: each lot's rate in sigmas from the baseline
centre line, in time order, which puts lots with different sample sizes on one scale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cusum_sums(z, k: float = 0.5, cap: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The upper and lower CUSUM sums as two arrays (see ``cusum``)."""
    z = np.asarray(z, dtype=float)
    upper, lower = np.zeros(len(z)), np.zeros(len(z))
    up = down = 0.0
    ceiling = float("inf") if cap is None else float(cap)
    for i, value in enumerate(z):
        up = min(ceiling, max(0.0, up + value - k))
        down = min(ceiling, max(0.0, down - value - k))
        upper[i], lower[i] = up, down
    return upper, lower


def cusum(z, k: float = 0.5, h: float = 5.0, cap: float | None = None) -> pd.DataFrame:
    """The tabular (two one-sided) CUSUM.

    ``upper[i] = max(0, upper[i-1] + z[i] - k)`` collects evidence of a rise, and
    ``lower[i] = max(0, lower[i-1] - z[i] - k)`` evidence of a fall; both start at zero. ``k`` is the slack, about
    half the shift (in sigmas) worth catching; a sum above ``h`` signals. The sums are not reset after a signal, so
    they stay above ``h`` for as long as the shift lasts.

    ``cap`` holds the sums at a ceiling (at least ``h``). It does not change when the first signal comes; it only
    lets the sums come back under ``h`` within a few lots once the rate has recovered, instead of staying up for
    as long as the shift lasted. None gives the classic unbounded sums.

    Returns one row per lot: upper, lower, signal_upper, signal_lower.
    """
    if cap is not None and cap < h:
        raise ValueError("the cap cannot be below the decision limit h")
    upper, lower = cusum_sums(z, k, cap)
    return pd.DataFrame({"upper": upper, "lower": lower, "signal_upper": upper > h, "signal_lower": lower > h})


def ewma_values(z, lam: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """The EWMA and its standard deviation after each lot, as two arrays (see ``ewma``)."""
    if not 0.0 < lam <= 1.0:
        raise ValueError("lam must be above 0 and at most 1")
    z = np.asarray(z, dtype=float)
    value, level = np.zeros(len(z)), 0.0
    for i, x in enumerate(z):
        level = lam * x + (1.0 - lam) * level
        value[i] = level
    steps = np.arange(1, len(z) + 1)
    return value, np.sqrt(lam / (2.0 - lam) * (1.0 - (1.0 - lam) ** (2 * steps)))


def ewma(z, lam: float = 0.2, width: float = 3.0) -> pd.DataFrame:
    """The exponentially weighted moving average.

    ``ewma[i] = lam * z[i] + (1 - lam) * ewma[i-1]``, starting from zero. Its standard deviation after i lots is
    ``sqrt(lam / (2 - lam) * (1 - (1 - lam)^(2 i)))``, and the limits are ``width`` of those either side of zero.

    Returns one row per lot: ewma, sigma, lcl, ucl, signal_upper, signal_lower.
    """
    value, sigma = ewma_values(z, lam)
    return pd.DataFrame({"ewma": value, "sigma": sigma, "lcl": -width * sigma, "ucl": width * sigma,
                         "signal_upper": value > width * sigma, "signal_lower": value < -width * sigma})
