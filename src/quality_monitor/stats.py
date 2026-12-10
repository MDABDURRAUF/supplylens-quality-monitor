"""Binomial and Poisson probabilities and a proportion interval, computed directly with numpy and math.

Nothing here comes from a table: each probability is summed from the distribution's own formula, in logs so that
large samples do not overflow.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

Z95 = 1.959963984540054  # the standard normal point that leaves 2.5% in each tail


def _check(n, p) -> tuple[int, float]:
    n, p = int(n), float(p)
    if n < 0:
        raise ValueError("n must be zero or more")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be between 0 and 1")
    return n, p


def binom_pmf(n: int, p: float, upto: int | None = None) -> np.ndarray:
    """P(X = k) for k = 0..``upto`` (default n) when X is binomial(n, p).

    Built from P(X = 0) = (1 - p)^n and the ratio P(k) / P(k - 1) = (n - k + 1) / k * p / (1 - p).
    """
    n, p = _check(n, p)
    upto = n if upto is None else max(0, min(int(upto), n))
    if p == 0.0:
        out = np.zeros(upto + 1)
        out[0] = 1.0
        return out
    if p == 1.0:
        out = np.zeros(upto + 1)
        if upto == n:
            out[n] = 1.0
        return out
    k = np.arange(1, upto + 1, dtype=float)
    steps = np.log(n - k + 1) - np.log(k) + math.log(p) - math.log1p(-p)
    return np.exp(n * math.log1p(-p) + np.concatenate([[0.0], np.cumsum(steps)]))


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X binomial(n, p)."""
    n, p = _check(n, p)
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return float(min(1.0, binom_pmf(n, p, upto=int(k)).sum()))


@lru_cache(maxsize=200_000)
def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X binomial(n, p): the chance of at least k defectives in a sample of n."""
    return float(max(0.0, 1.0 - binom_cdf(int(k) - 1, n, p)))


def poisson_pmf(mean: float, upto: int) -> np.ndarray:
    """P(X = k) for k = 0..``upto`` when X is Poisson with the given mean."""
    mean, upto = float(mean), max(0, int(upto))
    if mean < 0:
        raise ValueError("the mean must be zero or more")
    if mean == 0.0:
        out = np.zeros(upto + 1)
        out[0] = 1.0
        return out
    k = np.arange(1, upto + 1, dtype=float)
    return np.exp(-mean + np.concatenate([[0.0], np.cumsum(math.log(mean) - np.log(k))]))


def poisson_cdf(k: int, mean: float) -> float:
    """P(X <= k) for X Poisson with the given mean."""
    if k < 0:
        return 0.0
    return float(min(1.0, poisson_pmf(mean, int(k)).sum()))


@lru_cache(maxsize=200_000)
def poisson_sf(k: int, mean: float) -> float:
    """P(X >= k) for X Poisson with the given mean: the chance of at least k defects."""
    return float(max(0.0, 1.0 - poisson_cdf(int(k) - 1, mean)))


def normal_cdf(z: float) -> float:
    """The standard normal distribution function."""
    return 0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))


def wilson_interval(count: float, n: float, z: float = Z95) -> tuple[float, float]:
    """The Wilson score interval for a proportion ``count / n`` (95% by default).

    It behaves sensibly for the small counts that are normal in incoming inspection, where the plain
    "rate plus or minus two standard errors" interval can run below zero.
    """
    if n <= 0:
        return (float("nan"), float("nan"))
    p = count / n
    denom = 1.0 + z * z / n
    mid = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, mid - half), min(1.0, mid + half))


def rate_interval(count: float, units: float, z: float = Z95) -> tuple[float, float]:
    """An approximate interval for a rate of defects per unit (a Poisson count over ``units`` inspected).

    Uses the square-root transformation: (sqrt(count) -/+ z/2)^2 / units, with the lower end held at zero.
    """
    if units <= 0:
        return (float("nan"), float("nan"))
    root = math.sqrt(max(count, 0.0))
    return (max(0.0, root - z / 2.0) ** 2 / units, (root + z / 2.0) ** 2 / units)
