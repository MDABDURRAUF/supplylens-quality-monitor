"""The supplier quality scorecard and a simple cost-of-poor-quality estimate."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .alerts import MonitorConfig, MonitorResult, alerts, monitor
from .rates import ppm, rate_table

TREND_Z = 2.0


def trend_z(defectives_recent: float, inspected_recent: float, defectives_prior: float, inspected_prior: float) -> float:
    """How many standard errors the recent defect rate is above the prior one (two-proportion z, pooled).

    NaN when either period has no inspected units or no defectives were found in either.
    """
    if inspected_recent <= 0 or inspected_prior <= 0:
        return float("nan")
    pooled = (defectives_recent + defectives_prior) / (inspected_recent + inspected_prior)
    spread = math.sqrt(pooled * (1.0 - pooled) * (1.0 / inspected_recent + 1.0 / inspected_prior))
    if spread == 0:
        return float("nan")
    return (defectives_recent / inspected_recent - defectives_prior / inspected_prior) / spread


def supplier_scorecard(lots: pd.DataFrame, config: MonitorConfig | None = None, result: MonitorResult | None = None,
                       recent_months: int = 3) -> pd.DataFrame:
    """One row per supplier: volume, PPM, lot rejection rate, open alerts and trend. Worst first.

    ``trend`` compares the defect rate of the last ``recent_months`` months of the data with the same number of
    months before: "worsening" or "improving" when the two differ by at least two standard errors, otherwise
    "steady" ("n/a" when one of the periods is empty). ``open_alerts`` counts the supplier's open alerts from the
    monitor. No overall grade is given: the columns are not weighed against each other.
    """
    result = result if result is not None else monitor(lots, config)
    card = rate_table(lots, by="supplier").rename(columns={"rejection_rate": "lot_rejection_rate"})
    card.insert(1, "parts", card["supplier"].map(lots.groupby("supplier")["part"].nunique()))

    open_alerts = alerts(result, status="open")
    by = list(result.config.by)
    card["open_alerts"] = card["supplier"].map(open_alerts.groupby("supplier").size()).fillna(0).astype(int) if "supplier" in by else 0
    covered = result.series[result.series["monitored"]]
    card["series_monitored"] = card["supplier"].map(covered.groupby("supplier").size()).fillna(0).astype(int) if "supplier" in by else 0

    end = lots["date"].max()
    middle, start = end - pd.DateOffset(months=recent_months), end - pd.DateOffset(months=2 * recent_months)
    recent = lots[lots["date"] > middle].groupby("supplier")[["defectives", "sample_size"]].sum()
    prior = lots[(lots["date"] > start) & (lots["date"] <= middle)].groupby("supplier")[["defectives", "sample_size"]].sum()
    recent, prior = recent.reindex(card["supplier"]).fillna(0.0), prior.reindex(card["supplier"]).fillna(0.0)
    card["ppm_recent"] = ppm(recent["defectives"].to_numpy(), recent["sample_size"].to_numpy())
    card["ppm_prior"] = ppm(prior["defectives"].to_numpy(), prior["sample_size"].to_numpy())
    z = [trend_z(a, b, c, d) for a, b, c, d in zip(recent["defectives"], recent["sample_size"], prior["defectives"], prior["sample_size"])]
    card["trend_z"] = z
    card["trend"] = ["n/a" if np.isnan(v) else "worsening" if v >= TREND_Z else "improving" if v <= -TREND_Z else "steady" for v in z]
    columns = ["supplier", "parts", "lots", "inspected", "defectives", "ppm", "rejected_lots", "lot_rejection_rate", "open_alerts",
               "series_monitored", "ppm_recent", "ppm_prior", "trend_z", "trend"]
    return card[columns].sort_values(["open_alerts", "ppm"], ascending=[False, False], kind="stable").reset_index(drop=True)


@dataclass(frozen=True)
class CostInputs:
    """Your own unit costs, in any one currency. There are no defaults: the figures must come from you.

    ``defective_unit``   cost of each defective unit found at inspection (scrap, rework or return handling)
    ``rejected_lot``     cost of each rejected lot (sorting, paperwork, chasing a replacement)
    ``escaped_unit``     cost of each defective unit that gets past inspection and is found later
    """

    defective_unit: float
    rejected_lot: float
    escaped_unit: float

    def __post_init__(self):
        if min(self.defective_unit, self.rejected_lot, self.escaped_unit) < 0:
            raise ValueError("unit costs cannot be negative")


def cost_of_poor_quality(lots: pd.DataFrame, costs: CostInputs, by: str = "supplier") -> pd.DataFrame:
    """An estimate of what poor quality cost, per supplier or per part, largest first. An estimate, not accounting.

    Three parts are added up:

    - ``found_cost``: defectives found in the samples times ``costs.defective_unit``
    - ``rejected_lot_cost``: rejected lots times ``costs.rejected_lot``
    - ``escape_cost``: the estimated defectives in the uninspected part of accepted lots times ``costs.escaped_unit``.
      For each accepted lot that is (lot size - sample size) times the defect rate seen in the accepted lots of the
      same supplier and part. Lots with no disposition are treated as accepted.

    It leaves out line stoppages, warranty, lost sales and anything else not in the three unit costs.
    """
    if by not in ("supplier", "part"):
        raise ValueError("by must be 'supplier' or 'part'")
    accepted = lots["disposition"].ne("reject")
    frame = lots.assign(_accepted=accepted, _rejected=~accepted)
    passed = frame[frame["_accepted"]]
    rate = (passed.groupby(["supplier", "part"])["defectives"].sum() / passed.groupby(["supplier", "part"])["sample_size"].sum()).rename("_rate")
    frame = frame.join(rate, on=["supplier", "part"])
    frame["_escaped"] = np.where(frame["_accepted"], (frame["lot_size"] - frame["sample_size"]) * frame["_rate"].fillna(0.0), 0.0)
    out = frame.groupby(by).agg(lots=("_accepted", "size"), found_defectives=("defectives", "sum"), rejected_lots=("_rejected", "sum"),
                                escaped_defectives=("_escaped", "sum")).reset_index()
    out["found_cost"] = out["found_defectives"] * costs.defective_unit
    out["rejected_lot_cost"] = out["rejected_lots"] * costs.rejected_lot
    out["escape_cost"] = out["escaped_defectives"] * costs.escaped_unit
    out["total_cost"] = out["found_cost"] + out["rejected_lot_cost"] + out["escape_cost"]
    columns = [by, "lots", "found_defectives", "found_cost", "rejected_lots", "rejected_lot_cost", "escaped_defectives", "escape_cost",
               "total_cost"]
    return out[columns].sort_values("total_cost", ascending=False, kind="stable").reset_index(drop=True)
