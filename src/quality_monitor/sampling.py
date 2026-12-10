"""Single-sampling plans for acceptance inspection, worked out from the binomial distribution.

A plan (n, c) says: inspect n units from the lot and accept it if at most c are defective. Everything here is
computed from first principles. No plan is looked up in, or taken from, any standard's tables, and a plan found
here is not a plan "to" any standard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import binom_cdf


def _check_plan(n: int, c: int) -> tuple[int, int]:
    n, c = int(n), int(c)
    if n < 1 or c < 0 or c > n:
        raise ValueError("a plan needs a sample size n of at least 1 and an acceptance number c between 0 and n")
    return n, c


def accept_probability(n: int, c: int, defect_rate: float) -> float:
    """The chance that plan (n, c) accepts a lot whose share defective is ``defect_rate``: P(X <= c), X binomial(n, rate).

    The binomial model fits when the lot is much larger than the sample.
    """
    n, c = _check_plan(n, c)
    return binom_cdf(c, n, float(defect_rate))


def oc_curve(n: int, c: int, rates=None, points: int = 61) -> pd.DataFrame:
    """The operating-characteristic curve: chance of acceptance against the lot's share defective.

    Without ``rates`` the curve runs from zero to the rate at which fewer than 1 lot in 200 would be accepted.
    """
    n, c = _check_plan(n, c)
    if rates is None:
        top = (c + 1.0) / n
        while top < 1.0 and accept_probability(n, c, top) > 0.005:
            top = min(1.0, top * 1.25)
        rates = np.linspace(0.0, top, int(points))
    rates = np.asarray(rates, dtype=float)
    return pd.DataFrame({"defect_rate": rates, "p_accept": [accept_probability(n, c, p) for p in rates]})


def plan_risks(n: int, c: int, aql: float, ltpd: float) -> dict:
    """Producer's and consumer's risk of plan (n, c).

    ``producer_risk``: the chance of rejecting a lot that is exactly at the acceptable level ``aql``.
    ``consumer_risk``: the chance of accepting a lot that is as bad as ``ltpd``, the level you want to keep out.
    """
    if not 0.0 < aql < ltpd < 1.0:
        raise ValueError("need 0 < aql < ltpd < 1 (both as shares, for example 0.01 and 0.06)")
    n, c = _check_plan(n, c)
    return {"n": n, "c": c, "aql": float(aql), "ltpd": float(ltpd),
            "accept_at_aql": accept_probability(n, c, aql), "producer_risk": 1.0 - accept_probability(n, c, aql),
            "consumer_risk": accept_probability(n, c, ltpd)}


def find_plan(aql: float, ltpd: float, producer_risk: float = 0.05, consumer_risk: float = 0.10, max_n: int = 20000) -> dict:
    """The smallest single-sampling plan that meets both risks.

    Looks for the smallest n, with its acceptance number c, such that a lot at ``aql`` is rejected with probability
    at most ``producer_risk`` and a lot at ``ltpd`` is accepted with probability at most ``consumer_risk``.

    For each c = 0, 1, 2, ... it finds the smallest n that keeps the consumer's risk (acceptance falls as n grows),
    then checks the producer's risk at that n. The first c that passes gives the smallest n overall, because the
    n needed for the consumer's risk only grows with c. Raises ValueError if no plan exists up to ``max_n``.
    """
    if not 0.0 < aql < ltpd < 1.0:
        raise ValueError("need 0 < aql < ltpd < 1 (both as shares, for example 0.01 and 0.06)")
    if not (0.0 < producer_risk < 1.0 and 0.0 < consumer_risk < 1.0):
        raise ValueError("the risks must be between 0 and 1")
    for c in range(0, max_n):
        if accept_probability(max_n, c, ltpd) > consumer_risk:
            break  # even the largest sample allowed lets too many bad lots through at this c, and at any larger c
        low, high = c + 1, max_n
        while low < high:  # smallest n whose chance of accepting a lot at ltpd is within the consumer's risk
            mid = (low + high) // 2
            if accept_probability(mid, c, ltpd) <= consumer_risk:
                high = mid
            else:
                low = mid + 1
        if 1.0 - accept_probability(low, c, aql) <= producer_risk:
            return plan_risks(low, c, aql, ltpd)
    raise ValueError(f"no single-sampling plan with n up to {max_n} meets these risks; the two levels are too close together")


def simulate_acceptance(n: int, c: int, defect_rate: float, lots: int = 20000, rng=None) -> float:
    """Share of ``lots`` simulated lots accepted by plan (n, c): draw the defectives in each sample and count."""
    n, c = _check_plan(n, c)
    rng = np.random.default_rng(rng)
    return float((rng.binomial(n, float(defect_rate), int(lots)) <= c).mean())
