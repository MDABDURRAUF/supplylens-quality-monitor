"""Inspection lots: the expected table, validation, and a simulated set of lots with known injected shifts.

One table describes incoming inspection, one row per inspected lot:

``date``          when the lot was inspected
``supplier``      who delivered it
``part``          what it was
``lot_size``      units in the lot
``sample_size``   units inspected
``defectives``    inspected units with at least one defect
``defects``       optional: number of defects found (a unit can carry more than one); defaults to ``defectives``
``defect_type``   optional: the main defect found in the lot
``disposition``   optional: ``accept`` or ``reject``
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["date", "supplier", "part", "lot_size", "sample_size", "defectives"]
OPTIONAL = ["defects", "defect_type", "disposition"]
COLUMNS = REQUIRED + OPTIONAL
TRUTH_COLUMNS = ["supplier", "part", "event", "start_date", "full_effect_date", "end_date", "factor", "base_rate", "shifted_rate"]
EVENTS = ["jump", "drift", "bad_lot"]

_ACCEPT = {"accept", "accepted", "a", "pass", "passed", "ok", "1", "true", "yes", "y"}
_REJECT = {"reject", "rejected", "r", "fail", "failed", "0", "false", "no", "n"}

# Invented part families and the defects recorded for them. Used only by the simulation.
DEFECT_TYPES = {
    "machined": ["burr", "dimension out of tolerance", "surface scratch", "thread damage", "wrong chamfer"],
    "casting": ["porosity", "cold shut", "flash", "dimension out of tolerance", "crack"],
    "moulded": ["short shot", "sink mark", "flash", "warpage", "discolouration"],
    "stamped": ["burr", "dent", "dimension out of tolerance", "missing hole", "rust"],
    "electronic": ["solder defect", "missing component", "wrong component", "failed function test", "damaged connector"],
    "seal": ["tear", "flash", "hardness out of range", "dimension out of tolerance", "contamination"],
}


class SchemaError(ValueError):
    """Raised when the inspection table does not match the expected layout."""


@dataclass
class SampleData:
    """Simulated lots and the table of what was injected into them.

    ``truth`` has one row per supplier-part series and says whether the series is stable or carries a sudden
    jump, a slow drift or a single bad lot: ``start_date`` is the first affected lot, ``full_effect_date`` when a
    drift reaches its full size, ``end_date`` the last affected lot (empty when the shift lasts to the end of the
    data), ``factor`` what the rate was multiplied by. It exists to measure the methods; the monitor never reads it.
    """

    lots: pd.DataFrame
    truth: pd.DataFrame


def _whole_numbers(df: pd.DataFrame, column: str, problems: list[str]) -> pd.Series:
    values = pd.to_numeric(df[column], errors="coerce")
    bad = int((values.isna() | (values < 0) | (values != np.floor(values))).sum())
    if bad:
        problems.append(f"{bad} row(s) have a '{column}' that is not a whole number of zero or more")
    return values


def validate_lots(lots: pd.DataFrame) -> pd.DataFrame:
    """Check the inspection table and return a clean copy sorted by date, supplier and part.

    Raises ``SchemaError`` naming every problem found, with row counts. Nothing is dropped or repaired silently:
    the only values filled in are the optional columns (``defects`` from ``defectives``, an empty ``defect_type``,
    a missing ``disposition``).
    """
    if not isinstance(lots, pd.DataFrame):
        raise SchemaError("the inspection lots must be a table (a pandas DataFrame)")
    missing = [c for c in REQUIRED if c not in lots.columns]
    if missing:
        raise SchemaError(f"missing column(s): {', '.join(missing)}. Required: {', '.join(REQUIRED)}")
    if lots.empty:
        raise SchemaError("the inspection table has no rows")
    out = lots.copy()
    problems: list[str] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # pandas warns when it has to guess the date format; bad dates are counted below
        dates = pd.to_datetime(out["date"], errors="coerce")
    if int(dates.isna().sum()):
        problems.append(f"{int(dates.isna().sum())} row(s) have a 'date' that could not be read")
    for column in ("supplier", "part"):
        blank = int((out[column].isna() | (out[column].astype(str).str.strip() == "")).sum())
        if blank:
            problems.append(f"{blank} row(s) have no '{column}'")
    numbers = {c: _whole_numbers(out, c, problems) for c in ("lot_size", "sample_size", "defectives")}
    if "defects" in out.columns:
        numbers["defects"] = _whole_numbers(out, "defects", problems)
    if int((numbers["sample_size"] == 0).sum()):
        problems.append(f"{int((numbers['sample_size'] == 0).sum())} row(s) have a 'sample_size' of zero")
    over = int((numbers["sample_size"] > numbers["lot_size"]).sum())
    if over:
        problems.append(f"{over} row(s) have a 'sample_size' larger than the 'lot_size'")
    over = int((numbers["defectives"] > numbers["sample_size"]).sum())
    if over:
        problems.append(f"{over} row(s) have more 'defectives' than units inspected")
    if "defects" in numbers and int((numbers["defects"] < numbers["defectives"]).sum()):
        problems.append(f"{int((numbers['defects'] < numbers['defectives']).sum())} row(s) have fewer 'defects' than "
                        "'defectives' (each defective unit has at least one defect)")

    disposition = None
    if "disposition" in out.columns:
        text = out["disposition"].astype(str).str.strip().str.lower()
        blank = out["disposition"].isna() | text.isin(["", "nan", "none", "<na>"])
        unknown = int((~blank & ~text.isin(_ACCEPT | _REJECT)).sum())
        if unknown:
            problems.append(f"{unknown} row(s) have a 'disposition' that is neither accept nor reject")
        disposition = pd.Series(np.where(text.isin(_REJECT), "reject", "accept"), index=out.index, dtype=object).mask(blank)
    if problems:
        raise SchemaError("; ".join(problems))

    out["date"] = dates.dt.normalize()
    out["supplier"] = out["supplier"].astype(str).str.strip()
    out["part"] = out["part"].astype(str).str.strip()
    for column, values in numbers.items():
        out[column] = values.astype("int64")
    if "defects" not in out.columns:
        out["defects"] = out["defectives"]
    if "defect_type" in out.columns:
        kind = out["defect_type"].astype(object).where(out["defect_type"].notna(), "")
        out["defect_type"] = kind.astype(str).str.strip()
    else:
        out["defect_type"] = ""
    out["disposition"] = disposition if disposition is not None else pd.Series([None] * len(out), index=out.index, dtype=object)
    extra = [c for c in out.columns if c not in COLUMNS]
    return out[COLUMNS + extra].sort_values(["date", "supplier", "part"], kind="stable").reset_index(drop=True)


def load_lots(path) -> pd.DataFrame:
    """Read and validate inspection lots from a CSV file, or from ``lots.csv`` inside a folder."""
    path = Path(path)
    if path.is_dir():
        path = path / "lots.csv"
    if not path.exists():
        raise FileNotFoundError(f"no inspection file at {path}")
    return validate_lots(pd.read_csv(path, dtype={"supplier": str, "part": str, "defect_type": str, "disposition": str},
                                     keep_default_na=True))


def load_truth(path) -> pd.DataFrame:
    """Read the table of injected events written by ``save_sample`` (``truth.csv`` inside a folder, or the file itself)."""
    path = Path(path)
    if path.is_dir():
        path = path / "truth.csv"
    if not path.exists():
        raise FileNotFoundError(f"no truth table at {path}")
    truth = pd.read_csv(path, dtype={"supplier": str, "part": str}, parse_dates=["start_date", "full_effect_date", "end_date"])
    missing = [c for c in TRUTH_COLUMNS if c not in truth.columns]
    if missing:
        raise SchemaError(f"the truth table is missing column(s): {', '.join(missing)}")
    return truth


def save_sample(sample: SampleData, folder) -> Path:
    """Write ``lots.csv`` and ``truth.csv`` to a folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sample.lots.to_csv(folder / "lots.csv", index=False, date_format="%Y-%m-%d")
    sample.truth.to_csv(folder / "truth.csv", index=False, date_format="%Y-%m-%d")
    return folder


def generate_sample_data(seed: int = 3, suppliers: int = 36, months: int = 20, start: str = "2025-01-01",
                         lot_variation: float = 0.15) -> SampleData:
    """Simulate incoming inspection for a set of invented suppliers. Not real data.

    Each supplier delivers a handful of parts; each supplier-part series has its own defect rate, lot size and
    delivery rhythm. The true rate of every lot also wobbles a little around the series rate, so counts are slightly
    more variable than a pure binomial, as real inspection data usually is. About one series in four then gets one
    injected event after the first eight months: a sudden jump in the rate (half of them last, half are put right
    after two to five months), a slow drift upwards over three to six months, or a single bad lot. The rest stay
    stable. What was injected is returned in ``truth``. ``lot_variation`` is the size of the lot-to-lot wobble in
    the true rate (0 gives pure binomial counts).
    """
    rng = np.random.default_rng(seed)
    first = pd.Timestamp(start).normalize()
    days = int(((first + pd.DateOffset(months=months)) - first).days)
    families = list(DEFECT_TYPES)

    series, parts_by_family, part_number = [], {f: [] for f in families}, 1000
    for s in range(1, suppliers + 1):
        family = families[int(rng.integers(len(families)))]
        quality = float(np.exp(rng.normal(0.0, 0.35)))
        own: list[str] = []
        for _ in range(int(rng.integers(3, 9))):
            shared = [p for p in parts_by_family[family] if p not in own]
            if shared and rng.random() < 0.2:
                part = shared[int(rng.integers(len(shared)))]  # a part that another supplier also delivers
            else:
                part_number += 1
                part = f"P-{part_number}"
                parts_by_family[family].append(part)
            own.append(part)
            series.append((f"Supplier {s:02d}", part, family, quality))

    order = rng.permutation(len(series))
    n_jump, n_drift, n_bad = (int(round(share * len(series))) for share in (0.11, 0.08, 0.07))
    event_of = {int(i): "jump" for i in order[:n_jump]}
    event_of.update({int(i): "drift" for i in order[n_jump:n_jump + n_drift]})
    event_of.update({int(i): "bad_lot" for i in order[n_jump + n_drift:n_jump + n_drift + n_bad]})

    frames, truth = [], []
    for i, (supplier, part, family, quality) in enumerate(series):
        interval = float(rng.choice([7, 10, 14, 18, 35], p=[0.15, 0.25, 0.35, 0.20, 0.05]))
        t, day = float(rng.uniform(0, interval)), []
        while t < days:
            day.append(int(t))
            t += interval * float(rng.uniform(0.6, 1.4))
        day = np.array(day)
        n = len(day)
        base = float(np.clip(0.011 * quality * np.exp(rng.normal(0.0, 0.6)), 0.003, 0.05))
        typical = float(rng.choice([400, 800, 1500, 3000, 6000, 12000]))
        lot_size = np.maximum(50, np.round(typical * rng.uniform(0.8, 1.2, n))).astype(int)
        # An invented house rule for how many units to inspect; some lots get half or double the usual sample.
        sample_size = np.round(4.0 * np.sqrt(lot_size) * rng.choice([0.5, 1.0, 2.0], size=n, p=[0.1, 0.8, 0.1])).astype(int)
        sample_size = np.clip(sample_size, 20, lot_size)

        event, factor, multiplier = event_of.get(i, "stable"), 1.0, np.ones(n)
        start_date = full_date = end_date = pd.NaT
        event_day = float(rng.uniform(0.40 * days, 0.80 * days))
        after = np.flatnonzero(day >= event_day)
        if event != "stable" and len(after) == 0:
            event = "stable"
        if event == "jump":
            factor = float(rng.choice([1.5, 2.0, 2.5, 3.0, 4.0]))
            if rng.random() < 0.5:  # put right after two to five months
                after = after[day[after] <= event_day + float(rng.uniform(60, 150))]
                end_date = first + pd.Timedelta(days=int(day[after[-1]]))
            multiplier[after] = factor
            start_date = full_date = first + pd.Timedelta(days=int(day[after[0]]))
        elif event == "drift":
            factor, ramp = float(rng.choice([2.0, 2.5, 3.0, 4.0])), float(rng.uniform(90, 180))
            progress = np.clip((day[after] - event_day) / ramp, 0.0, 1.0)
            multiplier[after] = 1.0 + (factor - 1.0) * progress
            start_date = first + pd.Timedelta(days=int(day[after[0]]))
            full_date = first + pd.Timedelta(days=int(np.ceil(event_day + ramp)))
        elif event == "bad_lot":
            factor = float(rng.uniform(6.0, 12.0))
            after = after[[int(rng.integers(len(after)))]]
            multiplier[after] = factor
            start_date = full_date = end_date = first + pd.Timedelta(days=int(day[after[0]]))

        wobble = np.exp(rng.normal(0.0, 1.0, n) * lot_variation - lot_variation ** 2 / 2.0)
        rate = np.minimum(0.6, base * multiplier * wobble)
        defectives = rng.binomial(sample_size, rate)
        defects = defectives + rng.poisson(0.3 * sample_size * rate)
        defects = np.where(defectives == 0, 0, defects)
        expected = sample_size * base
        allowed = np.floor(2.0 * expected + np.sqrt(2.0 * expected)).astype(int)  # the buyer's own acceptance number

        types = DEFECT_TYPES[family]
        weights = rng.dirichlet(np.full(len(types), 0.8))
        main = rng.choice(len(types), size=n, p=weights)
        cause = int(rng.integers(len(types)))  # the defect behind the injected event
        in_event = np.zeros(n, dtype=bool)
        in_event[after] = event != "stable"
        main = np.where(in_event & (rng.random(n) < 0.7), cause, main)
        defect_type = np.where(defectives > 0, np.array(types, dtype=object)[main], "")

        frames.append(pd.DataFrame({
            "date": first + pd.to_timedelta(day, unit="D"), "supplier": supplier, "part": part, "lot_size": lot_size,
            "sample_size": sample_size, "defectives": defectives, "defects": defects, "defect_type": defect_type,
            "disposition": np.where(defectives > allowed, "reject", "accept")}))
        truth.append({"supplier": supplier, "part": part, "event": event, "start_date": start_date, "full_effect_date": full_date,
                      "end_date": end_date, "factor": round(factor, 2), "base_rate": round(base, 5),
                      "shifted_rate": round(min(0.6, base * factor), 5)})

    lots = validate_lots(pd.concat(frames, ignore_index=True))
    truth = pd.DataFrame(truth, columns=TRUTH_COLUMNS)
    truth["start_date"] = pd.to_datetime(truth["start_date"])
    truth["full_effect_date"] = pd.to_datetime(truth["full_effect_date"])
    truth["end_date"] = pd.to_datetime(truth["end_date"])
    return SampleData(lots=lots, truth=truth)
