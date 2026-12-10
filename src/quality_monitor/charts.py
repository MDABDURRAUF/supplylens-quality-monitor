"""Attribute control charts: the p-chart (share defective) and the u-chart (defects per unit).

Both allow a different sample size for every lot, so the limits step in and out with the sample size. The centre
line comes from a baseline (the lots marked ``baseline``) and stays fixed afterwards: later lots are judged against
it and never move it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import binom_sf, poisson_sf


def _prepare(count, size, baseline, center):
    count, size = np.asarray(count, dtype=float), np.asarray(size, dtype=float)
    if count.shape != size.shape or count.ndim != 1:
        raise ValueError("counts and sample sizes must be two lists of the same length")
    if len(size) and (size <= 0).any():
        raise ValueError("every sample size must be positive")
    base = np.ones(len(count), dtype=bool) if baseline is None else np.asarray(baseline, dtype=bool)
    if base.shape != count.shape:
        raise ValueError("the baseline marker must have one entry per lot")
    if center is None:
        if not base.any():
            raise ValueError("the baseline is empty, so there is nothing to set the centre line from")
        center = count[base].sum() / size[base].sum()
    return count, size, base, float(center)


def _frame(count, size, base, center, sigma, upper_cap, sigmas) -> pd.DataFrame:
    rate = count / size
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sigma > 0, (rate - center) / sigma, np.where(rate > center, np.inf, 0.0))
    ucl = center + sigmas * sigma
    return pd.DataFrame({"size": size, "count": count, "rate": rate, "center": center, "sigma": sigma,
                         "lcl": np.maximum(0.0, center - sigmas * sigma),
                         "ucl": ucl if upper_cap is None else np.minimum(upper_cap, ucl), "z": z, "baseline": base})


def p_chart(defectives, sample_size, baseline=None, center: float | None = None, sigmas: float = 3.0) -> pd.DataFrame:
    """A p-chart with variable sample size.

    Centre line: defectives in the baseline lots divided by units inspected in them (or ``center`` if you give a
    known rate). For a lot with sample size n: sigma = sqrt(center * (1 - center) / n), limits = centre -/+
    ``sigmas`` * sigma, held inside 0..1. ``z`` is the lot's rate in sigmas from the centre line.

    Returns one row per lot: size, count, rate, center, sigma, lcl, ucl, z, baseline.
    """
    count, size, base, center = _prepare(defectives, sample_size, baseline, center)
    if (count > size).any():
        raise ValueError("a lot cannot have more defectives than units inspected")
    sigma = np.sqrt(center * (1.0 - center) / size)
    return _frame(count, size, base, center, sigma, 1.0, sigmas)


def u_chart(defects, units, baseline=None, center: float | None = None, sigmas: float = 3.0) -> pd.DataFrame:
    """A u-chart (defects per unit) with variable sample size.

    Centre line: defects in the baseline lots divided by units inspected in them. For a lot of n units:
    sigma = sqrt(center / n), limits = centre -/+ ``sigmas`` * sigma, with the lower limit held at zero.

    Returns one row per lot: size, count, rate, center, sigma, lcl, ucl, z, baseline.
    """
    count, size, base, center = _prepare(defects, units, baseline, center)
    sigma = np.sqrt(center / size)
    return _frame(count, size, base, center, sigma, None, sigmas)


def tail_probability(count, size, center: float, kind: str = "p") -> np.ndarray:
    """For each lot, the chance of a count at least this high if the rate were still ``center``.

    Binomial for a p-chart, Poisson for a u-chart. With the small counts usual in incoming inspection the
    3-sigma limit is crossed by chance far more often than the textbook 1.35 in 1,000; this exact figure is not.
    """
    count, size = np.asarray(count, dtype=float), np.asarray(size, dtype=float)
    if kind == "p":
        return np.array([binom_sf(int(c), int(n), float(center)) for c, n in zip(count, size)])
    if kind == "u":
        return np.array([poisson_sf(int(c), float(n * center)) for c, n in zip(count, size)])
    raise ValueError("kind must be 'p' or 'u'")
