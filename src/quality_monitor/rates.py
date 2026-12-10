"""Defect rate, PPM and lot rejection rate by supplier, part and month, and the defect Pareto."""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUPS = ("supplier", "part", "month")
NOT_RECORDED = "(not recorded)"


def ppm(defectives, inspected):
    """Defective parts per million inspected: ``defectives / inspected * 1,000,000`` (NaN when nothing was inspected)."""
    defectives, inspected = np.asarray(defectives, dtype=float), np.asarray(inspected, dtype=float)
    out = np.full(np.broadcast(defectives, inspected).shape, np.nan)
    np.divide(defectives * 1e6, inspected, out=out, where=inspected > 0)
    return float(out) if out.ndim == 0 else out


def rate_table(lots: pd.DataFrame, by=("supplier",)) -> pd.DataFrame:
    """Lots, units inspected, defectives, defect rate, PPM, defects per unit and lot rejection rate for each group.

    ``by`` is any combination of ``supplier``, ``part`` and ``month`` (or an empty tuple for one overall row).
    The rejection rate is over lots that have a disposition; it is NaN where none was recorded.
    """
    by = [by] if isinstance(by, str) else list(by)
    unknown = [c for c in by if c not in GROUPS]
    if unknown:
        raise ValueError(f"cannot group by {', '.join(unknown)}; choose from {', '.join(GROUPS)}")
    frame = lots.assign(month=lots["date"].dt.to_period("M").dt.to_timestamp(),
                        _rated=lots["disposition"].notna().astype(int),
                        _rejected=(lots["disposition"] == "reject").astype(int), _lot=1)
    sums = {"lots": ("_lot", "sum"), "inspected": ("sample_size", "sum"), "defectives": ("defectives", "sum"),
            "defects": ("defects", "sum"), "rated_lots": ("_rated", "sum"), "rejected_lots": ("_rejected", "sum")}
    if by:
        out = frame.groupby(by, sort=True).agg(**sums).reset_index()
    else:
        out = pd.DataFrame([{name: frame[column].sum() for name, (column, _) in sums.items()}])
    out["defect_rate"] = out["defectives"] / out["inspected"]
    out["ppm"] = ppm(out["defectives"], out["inspected"])
    out["defects_per_unit"] = out["defects"] / out["inspected"]
    out["rejection_rate"] = (out["rejected_lots"] / out["rated_lots"]).where(out["rated_lots"] > 0)
    return out[by + ["lots", "inspected", "defectives", "defect_rate", "ppm", "defects", "defects_per_unit",
                     "rated_lots", "rejected_lots", "rejection_rate"]]


def summarise(lots: pd.DataFrame) -> dict:
    """The overall figures as a dictionary: lots, inspected, defectives, defect_rate, ppm, rejection_rate and so on."""
    return rate_table(lots, by=()).iloc[0].to_dict()


def defect_pareto(lots: pd.DataFrame, supplier: str | None = None, part: str | None = None) -> pd.DataFrame:
    """Defectives by defect type, largest first, with each type's share and the running share.

    Each lot's defectives are counted under the main defect type recorded for that lot. Lots with defectives but
    no type are shown as "(not recorded)".
    """
    frame = lots
    if supplier is not None:
        frame = frame[frame["supplier"] == supplier]
    if part is not None:
        frame = frame[frame["part"] == part]
    frame = frame[frame["defectives"] > 0]
    kind = frame["defect_type"].where(frame["defect_type"].astype(str).str.len() > 0, NOT_RECORDED)
    out = (frame.assign(defect_type=kind, _lot=1).groupby("defect_type")
           .agg(lots=("_lot", "sum"), defectives=("defectives", "sum")).reset_index()
           .sort_values(["defectives", "defect_type"], ascending=[False, True], kind="stable").reset_index(drop=True))
    total = out["defectives"].sum()
    out["share"] = out["defectives"] / total if total else np.nan
    out["cumulative_share"] = out["share"].cumsum()
    return out
