"""How well the methods work, measured on simulated lots where the injected shifts are known.

For each method the questions are the same: what share of the injected shifts did it flag, how many lots and days
after the shift began, and how often did it raise an alarm on a series where nothing was injected. The truth table
is used here and nowhere else.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .alerts import DEFAULT_RULES, MonitorConfig, alerts, baseline_end, chart_series, monitor
from .data import EVENTS, SampleData, generate_sample_data
from .sampling import accept_probability, simulate_acceptance

METHODS = {
    "3-sigma limit only": ("beyond_3_sigma",),
    "Run rules": ("beyond_3_sigma", "two_of_three", "run_of_eight"),
    "CUSUM": ("cusum",),
    "EWMA": ("ewma",),
    "Combined (all five)": ("beyond_3_sigma", "two_of_three", "run_of_eight", "cusum", "ewma"),
    "Exact limit only": ("exact_limit",),
    "Exact limit + CUSUM (default)": DEFAULT_RULES,
}


def _alarms(signal: np.ndarray, quiet: int) -> int:
    """Number of separate alarms, grouped as the alert list groups them: flagged lots within ``quiet`` lots are one alarm."""
    where = np.flatnonzero(signal)
    return 0 if len(where) == 0 else 1 + int((np.diff(where) > quiet).sum())


def series_outcomes(sample: SampleData, config: MonitorConfig | None = None, methods: dict | None = None) -> pd.DataFrame:
    """One row per series and method: was the injected event flagged, how fast, and how many alarms on stable lots.

    An event counts as detected at the first flagged lot from its first affected lot to its last (the end of the
    data for a shift that lasts); a single bad lot counts only if that lot itself is flagged. Series the monitor
    does not cover (too few baseline lots) count as not detected. A flag raised by chance during the event counts
    as a detection too, which flatters the methods that raise many alarms. Series are matched on supplier and part, so ``config.by`` must be the default.
    """
    config = config or MonitorConfig()
    methods = methods or METHODS
    if tuple(config.by) != ("supplier", "part"):
        raise ValueError("the evaluation works on supplier-part series")
    result = monitor(sample.lots, config)
    charts = {key: chart for key, chart in result.points.groupby(["supplier", "part"], sort=False)} if len(result.points) else {}
    rows = []
    for truth in sample.truth.itertuples(index=False):
        chart = charts.get((truth.supplier, truth.part))
        base = {"supplier": truth.supplier, "part": truth.part, "event": truth.event, "factor": truth.factor,
                "monitored": chart is not None}
        if chart is None:
            rows.extend(base | {"method": m, "expected_per_lot": np.nan, "detected": False, "lots_to_detect": np.nan,
                                "days_to_detect": np.nan, "quiet_lots": 0, "false_alarms": 0, "any_false_alarm": False} for m in methods)
            continue
        live = ~chart["baseline"].to_numpy()
        dates = chart["date"].to_numpy()[live]
        expected = float(chart["center"].iloc[0] * np.median(chart["size"].to_numpy()))
        start = int(np.searchsorted(dates, np.datetime64(truth.start_date))) if truth.event != "stable" else len(dates)
        stop = len(dates) if pd.isna(truth.end_date) else int(np.searchsorted(dates, np.datetime64(truth.end_date), side="right"))
        for name, rules in methods.items():
            signal = np.logical_or.reduce([chart[r].to_numpy()[live] for r in rules])
            row = base | {"method": name, "expected_per_lot": expected, "detected": False, "lots_to_detect": np.nan,
                          "days_to_detect": np.nan, "quiet_lots": start, "false_alarms": _alarms(signal[:start], config.quiet_lots),
                          "any_false_alarm": bool(signal[:start].any())}
            if truth.event != "stable" and signal[start:stop].any():
                hit = start + int(np.argmax(signal[start:stop]))
                row.update(detected=True, lots_to_detect=float(hit - start + 1),
                           days_to_detect=float((dates[hit] - dates[start]) / np.timedelta64(1, "D")))
            rows.append(row)
    return pd.DataFrame(rows)


def _median(values: pd.Series) -> float:
    values = values.dropna()
    return float(values.median()) if len(values) else float("nan")


def detection_performance(sample: SampleData | None = None, config: MonitorConfig | None = None,
                          outcomes: pd.DataFrame | None = None) -> pd.DataFrame:
    """The trade-off table, one row per method.

    ``detected``: share of all injected events flagged, and the same for jumps, drifts and single bad lots.
    ``median_lots_to_detect`` / ``median_days_to_detect``: over the detected jumps and drifts, counted from the
    first affected lot (1 lot = caught on the first affected lot).
    ``false_alarms_per_1000_lots``: separate alarms per 1,000 monitored lots of the stable series (flagged lots
    within ``quiet_lots`` of each other are one alarm, as in the alert list).
    ``stable_series_with_alarm``: share of stable, monitored series with at least one alarm in the period.
    """
    if outcomes is None:
        outcomes = series_outcomes(sample if sample is not None else generate_sample_data(), config)
    rows = []
    for name, group in outcomes.groupby("method", sort=False):
        events, stable = group[group["event"] != "stable"], group[(group["event"] == "stable") & group["monitored"]]
        sustained = events[events["event"].isin(["jump", "drift"]) & events["detected"]]
        row = {"method": name, "events": len(events), "detected": events["detected"].mean() if len(events) else np.nan}
        for event in EVENTS:
            of_kind = events[events["event"] == event]
            row[f"{event}_detected"] = of_kind["detected"].mean() if len(of_kind) else np.nan
        row.update(median_lots_to_detect=_median(sustained["lots_to_detect"]), median_days_to_detect=_median(sustained["days_to_detect"]),
                   stable_series=len(stable), stable_lots=int(stable["quiet_lots"].sum()), false_alarms=int(stable["false_alarms"].sum()))
        row["false_alarms_per_1000_lots"] = 1000.0 * row["false_alarms"] / row["stable_lots"] if row["stable_lots"] else np.nan
        row["stable_series_with_alarm"] = stable["any_false_alarm"].mean() if len(stable) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def detection_by_event(sample: SampleData | None = None, config: MonitorConfig | None = None,
                       outcomes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Detection by method and kind of event: how many, share detected, median lots and days to detection."""
    if outcomes is None:
        outcomes = series_outcomes(sample if sample is not None else generate_sample_data(), config)
    events = outcomes[outcomes["event"] != "stable"]
    rows = []
    for (name, event), group in events.groupby(["method", "event"], sort=False):
        found = group[group["detected"]]
        rows.append({"method": name, "event": event, "events": len(group), "detected": int(group["detected"].sum()),
                     "share_detected": group["detected"].mean(), "median_lots_to_detect": _median(found["lots_to_detect"]),
                     "median_days_to_detect": _median(found["days_to_detect"])})
    order = {e: i for i, e in enumerate(EVENTS)}
    out = pd.DataFrame(rows)
    return out.assign(_m=out["method"].map({m: i for i, m in enumerate(outcomes["method"].unique())}), _e=out["event"].map(order)) \
              .sort_values(["_m", "_e"]).drop(columns=["_m", "_e"]).reset_index(drop=True)


def detection_by_size(outcomes: pd.DataFrame, method: str = "Exact limit + CUSUM (default)", event: str = "jump") -> pd.DataFrame:
    """Detection of one kind of event by the size of the shift (the factor the rate was multiplied by)."""
    group = outcomes[(outcomes["method"] == method) & (outcomes["event"] == event)]
    rows = [{"factor": factor, "events": len(g), "share_detected": g["detected"].mean(),
             "median_lots_to_detect": _median(g.loc[g["detected"], "lots_to_detect"])} for factor, g in group.groupby("factor")]
    return pd.DataFrame(rows, columns=["factor", "events", "share_detected", "median_lots_to_detect"])


def detection_by_expected_count(outcomes: pd.DataFrame, method: str = "Exact limit + CUSUM (default)",
                                edges=(0.0, 1.0, 3.0, np.inf)) -> pd.DataFrame:
    """Detection of jumps and drifts by how many defectives a typical sample is expected to hold at the baseline rate.

    This is where small samples show: with less than one expected defective per sample, each lot says little.
    """
    group = outcomes[(outcomes["method"] == method) & outcomes["event"].isin(["jump", "drift"]) & outcomes["monitored"]]
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        g = group[(group["expected_per_lot"] >= low) & (group["expected_per_lot"] < high)]
        label = f"under {high:g}" if low == 0 else f"{low:g} or more" if np.isinf(high) else f"{low:g} to {high:g}"
        rows.append({"expected_defectives_per_sample": label, "events": len(g),
                     "share_detected": g["detected"].mean() if len(g) else np.nan,
                     "median_lots_to_detect": _median(g.loc[g["detected"], "lots_to_detect"])})
    return pd.DataFrame(rows)


def change_point_accuracy(sample: SampleData, config: MonitorConfig | None = None, event: str = "jump") -> dict:
    """How close the estimated change date is to the true start, for the injected events of one kind that raised an alert.

    Returns the number of events compared, the median absolute error in lots and in days, and the share of
    estimates within two lots of the true first affected lot.
    """
    config = config or MonitorConfig()
    result = monitor(sample.lots, config)
    found = alerts(result)
    errors_lots, errors_days = [], []
    for truth in sample.truth[sample.truth["event"] == event].itertuples(index=False):
        until = truth.end_date if pd.notna(truth.end_date) else found["first_signal"].max()
        mine = found[(found["supplier"] == truth.supplier) & (found["part"] == truth.part) & (found["first_signal"] >= truth.start_date)
                     & (found["first_signal"] <= until)]
        if mine.empty:
            continue
        estimate = mine.sort_values("first_signal")["change_date"].iloc[0]
        dates = result.chart(truth.supplier, truth.part)["date"].to_numpy()
        at, true_at = int(np.searchsorted(dates, np.datetime64(estimate))), int(np.searchsorted(dates, np.datetime64(truth.start_date)))
        errors_lots.append(abs(at - true_at))
        errors_days.append(abs((estimate - truth.start_date).days))
    errors_lots = np.array(errors_lots, dtype=float)
    return {"events": int(len(errors_lots)),
            "median_error_lots": float(np.median(errors_lots)) if len(errors_lots) else float("nan"),
            "median_error_days": float(np.median(errors_days)) if len(errors_days) else float("nan"),
            "within_two_lots": float((errors_lots <= 2).mean()) if len(errors_lots) else float("nan")}


def oc_check(n: int, c: int, rates=None, lots: int = 20000, seed: int = 0) -> pd.DataFrame:
    """The computed chance of acceptance next to a direct simulation of ``lots`` inspected lots at each defect rate."""
    rates = np.array([0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12] if rates is None else rates, dtype=float)
    rng = np.random.default_rng(seed)
    rows = []
    for p in rates:
        computed, simulated = accept_probability(n, c, p), simulate_acceptance(n, c, p, lots, rng)
        rows.append({"defect_rate": float(p), "computed": computed, "simulated": simulated, "difference": simulated - computed,
                     "simulation_standard_error": float(np.sqrt(max(computed * (1 - computed), 0.0) / lots))})
    return pd.DataFrame(rows)


def pooled_outcomes(seeds=range(1, 11), config: MonitorConfig | None = None) -> pd.DataFrame:
    """``series_outcomes`` for several simulated data sets, stacked, with a ``seed`` column.

    Pooling gives enough events to break detection down by shift size or by expected count.
    """
    return pd.concat([series_outcomes(generate_sample_data(seed=int(seed)), config).assign(seed=int(seed)) for seed in seeds],
                     ignore_index=True)


def seed_check(seeds=range(1, 11), config: MonitorConfig | None = None, outcomes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Repeat the measurement on other simulated data sets. One row per seed and method."""
    outcomes = pooled_outcomes(seeds, config) if outcomes is None else outcomes
    out = pd.concat([detection_performance(outcomes=group).assign(seed=int(seed)) for seed, group in outcomes.groupby("seed", sort=True)],
                    ignore_index=True)
    return out[["seed"] + [c for c in out.columns if c != "seed"]]


def seed_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Average, lowest and highest across seeds of the share detected, lots to detection and false alarms, per method."""
    rows = []
    for name, group in table.groupby("method", sort=False):
        row = {"method": name, "seeds": group["seed"].nunique()}
        for column in ("detected", "median_lots_to_detect", "false_alarms_per_1000_lots", "stable_series_with_alarm"):
            row[f"{column}_mean"], row[f"{column}_min"], row[f"{column}_max"] = group[column].mean(), group[column].min(), group[column].max()
        rows.append(row)
    return pd.DataFrame(rows)


def summary(sample: SampleData, config: MonitorConfig | None = None) -> dict:
    """Counts describing the simulated data and what the monitor covers: lots, series, events, baseline end."""
    config = config or MonitorConfig()
    result = monitor(sample.lots, config)
    series, truth = result.series, sample.truth
    merged = truth.merge(series[["supplier", "part", "monitored"]], on=["supplier", "part"], how="left")
    events = merged[merged["event"] != "stable"]
    return {"lots": len(sample.lots), "suppliers": sample.lots["supplier"].nunique(), "parts": sample.lots["part"].nunique(),
            "series": len(truth), "first_date": sample.lots["date"].min(), "last_date": sample.lots["date"].max(),
            "baseline_end": result.baseline_end, "monitored_series": int(series["monitored"].sum()),
            "monitored_lots": int((~result.points["baseline"]).sum()) if len(result.points) else 0,
            "events": {e: int((truth["event"] == e).sum()) for e in EVENTS}, "stable_series": int((truth["event"] == "stable").sum()),
            "events_not_monitored": int((~events["monitored"].eq(True)).sum()),
            "median_sample_size": float(sample.lots["sample_size"].median()),
            "overall_defect_rate": float(sample.lots["defectives"].sum() / sample.lots["sample_size"].sum())}


def false_alarm_sources(seeds=range(1, 6), config: MonitorConfig | None = None, methods: dict | None = None) -> pd.DataFrame:
    """Where the false alarms on stable series come from. One row per scenario and method.

    The stable series are charted four ways: as simulated (limits from the baseline lots, true rate wobbling from
    lot to lot), without the wobble, with the true rate given instead of estimated, and with both. What is left in
    the last scenario is the method itself on small counts.
    """
    config = config or MonitorConfig()
    methods = methods or METHODS
    scenarios = [("as simulated", 0.15, False), ("no lot-to-lot variation", 0.0, False),
                 ("true rate known", 0.15, True), ("no variation, true rate known", 0.0, True)]
    counts = {(s[0], m): [0, 0] for s in scenarios for m in methods}
    for seed in seeds:
        for variation in (0.15, 0.0):
            sample = generate_sample_data(seed=int(seed), lot_variation=variation)
            end = baseline_end(sample.lots, config)
            groups = {key: g for key, g in sample.lots.groupby(["supplier", "part"], sort=False)}
            for truth in sample.truth[sample.truth["event"] == "stable"].itertuples(index=False):
                group = groups[(truth.supplier, truth.part)]
                n_base = int((group["date"] < end).sum())
                if n_base < config.min_baseline_lots or n_base == len(group):
                    continue
                for name, wobble, known in scenarios:
                    if wobble != variation:
                        continue
                    chart = chart_series(group, config, end, center=float(truth.base_rate) if known else None)
                    live = ~chart["baseline"].to_numpy()
                    for method, rules in methods.items():
                        signal = np.logical_or.reduce([chart[r].to_numpy()[live] for r in rules])
                        counts[(name, method)][0] += _alarms(signal, config.quiet_lots)
                        counts[(name, method)][1] += int(live.sum())
    return pd.DataFrame([{"scenario": name, "method": method, "stable_lots": lots, "false_alarms": alarms,
                          "false_alarms_per_1000_lots": 1000.0 * alarms / lots if lots else np.nan}
                         for (name, method), (alarms, lots) in counts.items()])


def alert_precision(sample: SampleData, config: MonitorConfig | None = None) -> dict:
    """How many of the alerts in the alert list are real: raised while an injected event was in effect.

    An alert counts as matching when its series carries an injected event and the alert's flagged lots overlap the
    event (from its first affected lot to its last, or to the end of the data for a shift that lasts). Every other
    alert is a false alarm, including one raised on an affected series before the event began.
    """
    found = alerts(monitor(sample.lots, config or MonitorConfig()))
    merged = found.merge(sample.truth, on=["supplier", "part"], how="left")
    end = merged["end_date"].fillna(sample.lots["date"].max())
    real = (merged["event"] != "stable") & (merged["last_signal"] >= merged["start_date"]) & (merged["first_signal"] <= end)
    return {"alerts": int(len(merged)), "matching_an_event": int(real.sum()), "false_alarms": int((~real).sum()),
            "share_matching": float(real.mean()) if len(merged) else float("nan"),
            "open_alerts": int((merged["status"] == "open").sum()), "open_matching": int((real & (merged["status"] == "open")).sum())}
