"""The monitor: limits from a baseline period, rules on every later lot, and an alert list with a change-point estimate.

``monitor`` splits the lots into series (supplier and part by default), sets each series' centre line from the lots
before the end of the baseline period, and applies every rule to the lots after it. ``alerts`` turns the flagged
lots into a list: which rule fired and when, when the rate most likely changed, and the rate before and after
with an interval.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .charts import p_chart, tail_probability, u_chart
from .rules import beyond_limit, run_same_side, two_of_three
from .sequential import cusum_sums, ewma_values
from .stats import binom_cdf, poisson_cdf, rate_interval, wilson_interval

RULES = ("beyond_3_sigma", "exact_limit", "two_of_three", "run_of_eight", "cusum", "ewma")
RULE_LABELS = {
    "beyond_3_sigma": "point beyond 3 sigma",
    "exact_limit": "count beyond the exact limit",
    "two_of_three": "2 of 3 beyond 2 sigma",
    "run_of_eight": "run on one side of the centre line",
    "cusum": "CUSUM",
    "ewma": "EWMA",
}
DEFAULT_RULES = ("exact_limit", "cusum")
ALERT_COLUMNS = ["status", "pattern", "first_signal", "last_signal", "signal_lots", "rules", "change_date", "lots_since_change",
                 "rate_before", "before_low", "before_high", "rate_after", "after_low", "after_high", "ratio", "sentence"]


@dataclass(frozen=True)
class MonitorConfig:
    """Settings for the monitor. The defaults are starting points, not standards; change them to suit your data.

    ``by``                  columns that define a series: ("supplier", "part"), ("supplier",) or ("part",)
    ``kind``                "p" for share defective, "u" for defects per unit
    ``baseline_end``        lots dated before this set the limits; when None, the first ``baseline_months`` of the data
    ``min_baseline_lots``   a series with fewer baseline lots is not monitored
    ``rules``               the rules that raise an alert (see ``RULES``)
    ``direction``           "up" watches for a rise in the defect rate; "both" also flags a fall
    ``alpha``               tail probability for the exact limit (0.00135 is the one-sided 3-sigma figure)
    ``cusum_k, cusum_h``    CUSUM slack and decision limit, in sigmas. The defaults (0.75 and 6) are wider than the
                            textbook 0.5 and 5, which raised too many false alarms on small counts (see the README)
    ``cusum_cap``           the CUSUM is held at this multiple of ``cusum_h``, so that it clears within a few lots once the
                            rate recovers (None: no ceiling)
    ``ewma_lambda, ewma_width``  EWMA weight on the latest lot and limit width in its own sigmas (4, not the textbook 3,
                            for the same reason)
    ``quiet_lots``          an alert closes once this many lots in a row pass without a signal
    """

    by: tuple = ("supplier", "part")
    kind: str = "p"
    baseline_end: object = None
    baseline_months: int = 6
    min_baseline_lots: int = 8
    rules: tuple = DEFAULT_RULES
    direction: str = "up"
    sigmas: float = 3.0
    alpha: float = 0.00135
    run_length: int = 8
    cusum_k: float = 0.75
    cusum_h: float = 6.0
    cusum_cap: float | None = 1.5
    ewma_lambda: float = 0.2
    ewma_width: float = 4.0
    quiet_lots: int = 6

    def __post_init__(self):
        by = (self.by,) if isinstance(self.by, str) else tuple(self.by)
        object.__setattr__(self, "by", by)
        object.__setattr__(self, "rules", (self.rules,) if isinstance(self.rules, str) else tuple(self.rules))
        if not by or any(c not in ("supplier", "part") for c in by):
            raise ValueError("by must be made of 'supplier' and/or 'part'")
        if self.kind not in ("p", "u"):
            raise ValueError("kind must be 'p' (share defective) or 'u' (defects per unit)")
        if self.direction not in ("up", "both"):
            raise ValueError("direction must be 'up' or 'both'")
        unknown = [r for r in self.rules if r not in RULES]
        if unknown or not self.rules:
            raise ValueError(f"unknown rule(s): {', '.join(unknown) or 'none given'}; choose from {', '.join(RULES)}")
        if self.cusum_cap is not None and self.cusum_cap < 1:
            raise ValueError("cusum_cap is a multiple of cusum_h and cannot be below 1")
        if self.min_baseline_lots < 1 or self.quiet_lots < 1:
            raise ValueError("min_baseline_lots and quiet_lots must be at least 1")


@dataclass
class MonitorResult:
    """What ``monitor`` returns.

    ``points``   one row per lot of every monitored series: the chart values, each rule's flag, and ``signal``
                 (the columns of ``chart_series``, with the series' supplier and/or part in front)
    ``series``   one row per series: lots, baseline lots, the centre line, whether it is monitored and if not why
    """

    points: pd.DataFrame
    series: pd.DataFrame
    baseline_end: pd.Timestamp
    config: MonitorConfig = field(default_factory=MonitorConfig)

    def chart(self, *key) -> pd.DataFrame:
        """The chart rows for one series, for example ``result.chart("Supplier 07", "P-1023")``."""
        mask = np.ones(len(self.points), dtype=bool)
        for column, value in zip(self.config.by, key):
            mask &= (self.points[column] == value).to_numpy()
        return self.points[mask].reset_index(drop=True)


def baseline_end(lots: pd.DataFrame, config: MonitorConfig | None = None) -> pd.Timestamp:
    """The date the baseline period ends: ``config.baseline_end``, or the first lot date plus ``baseline_months``."""
    config = config or MonitorConfig()
    if config.baseline_end is not None:
        return pd.Timestamp(config.baseline_end).normalize()
    return (lots["date"].min() + pd.DateOffset(months=int(config.baseline_months))).normalize()


def _chart_columns(dates, count, size, end, config: MonitorConfig, center: float | None = None) -> dict:
    """The chart and rule columns for one series, as arrays in date order."""
    base = dates < np.datetime64(end)
    if not base.any():
        raise ValueError("the series has no lots in the baseline period")
    # No defectives at all in the baseline would put the centre line at zero and make every later defective an
    # alarm. Half a defective over the baseline is used instead.
    floored = center is None and count[base].sum() == 0
    if floored:
        center = 0.5 / size[base].sum()
    chart = (p_chart if config.kind == "p" else u_chart)(count, size, base, center=center, sigmas=config.sigmas)
    out = {name: chart[name].to_numpy() for name in chart.columns}
    center = float(out["center"][0])

    live = ~base
    z = out["z"][live]
    side = "upper" if config.direction == "up" else "both"
    n = len(count)
    flags = {name: np.zeros(n, dtype=bool) for name in RULES}
    tail = np.full(n, np.nan)
    sums, average, average_limit = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    if live.any():
        tail[live] = tail_probability(count[live], size[live], center, config.kind)
        exact = tail[live] < config.alpha
        if side == "both":
            below = np.array([binom_cdf(int(c), int(m), center) if config.kind == "p" else poisson_cdf(int(c), m * center)
                              for c, m in zip(count[live], size[live])])
            exact |= below < config.alpha
        up, down = cusum_sums(z, config.cusum_k, None if config.cusum_cap is None else config.cusum_cap * config.cusum_h)
        level, spread = ewma_values(z, config.ewma_lambda)
        flags["beyond_3_sigma"][live] = beyond_limit(z, config.sigmas, side)
        flags["exact_limit"][live] = exact
        flags["two_of_three"][live] = two_of_three(z, 2.0, side)
        flags["run_of_eight"][live] = run_same_side(z, config.run_length, side)
        flags["cusum"][live] = (up > config.cusum_h) | ((down > config.cusum_h) & (side == "both"))
        flags["ewma"][live] = (level > config.ewma_width * spread) | ((level < -config.ewma_width * spread) & (side == "both"))
        sums[live], average[live], average_limit[live] = up, level, config.ewma_width * spread
    out.update(center_floored=np.full(n, bool(floored)), tail_prob=tail, cusum_value=sums, ewma_value=average, ewma_limit=average_limit)
    out.update(flags)
    out["signal"] = np.logical_or.reduce([flags[name] for name in config.rules])
    fired = np.array([""] * n, dtype=object)
    for i in np.flatnonzero(out["signal"]):
        fired[i] = "; ".join(RULE_LABELS[name] for name in config.rules if flags[name][i])
    out["rules_fired"] = fired
    return out


def chart_series(lots: pd.DataFrame, config: MonitorConfig | None = None, end=None, center: float | None = None) -> pd.DataFrame:
    """Chart one series: limits from its baseline lots, then every rule on the lots after the baseline.

    ``lots`` holds the lots of a single series. Returns one row per lot with the chart columns (date, size, count,
    rate, center, sigma, lcl, ucl, z, baseline), ``tail_prob``, ``cusum_value``, ``ewma_value`` and ``ewma_limit``,
    one True/False column per rule in ``RULES``, ``signal`` (any rule in ``config.rules``) and ``rules_fired``.
    ``center`` replaces the baseline estimate with a rate you already know. Raises ValueError when the series has
    no baseline lots.
    """
    config = config or MonitorConfig()
    end = baseline_end(lots, config) if end is None else pd.Timestamp(end)
    lots = lots.sort_values("date", kind="stable")
    columns = _chart_columns(lots["date"].to_numpy(), lots["defectives" if config.kind == "p" else "defects"].to_numpy(dtype=float),
                             lots["sample_size"].to_numpy(dtype=float), end, config, center)
    return pd.DataFrame({"date": lots["date"].to_numpy(), "lot_size": lots["lot_size"].to_numpy()} | columns)


def monitor(lots: pd.DataFrame, config: MonitorConfig | None = None, as_of=None) -> MonitorResult:
    """Chart every series and apply the rules.

    Limits for a series come only from its lots dated before the end of the baseline period; the rules run on the
    lots after it. A series with fewer than ``config.min_baseline_lots`` baseline lots, or with no lots after the
    baseline, is listed in ``series`` with the reason and is not monitored. ``as_of`` ignores lots after that date.
    """
    config = config or MonitorConfig()
    if as_of is not None:
        lots = lots[lots["date"] <= pd.Timestamp(as_of)]
    if lots.empty:
        raise ValueError("there are no lots to monitor")
    end = baseline_end(lots, config)
    by = list(config.by)
    lots = lots.sort_values(by + ["date"], kind="stable").reset_index(drop=True)
    keys = lots.groupby(by, sort=False).ngroup().to_numpy()
    edges = np.concatenate([[0], np.flatnonzero(keys[1:] != keys[:-1]) + 1, [len(lots)]])
    dates = lots["date"].to_numpy()
    count = lots["defectives" if config.kind == "p" else "defects"].to_numpy(dtype=float)
    size = lots["sample_size"].to_numpy(dtype=float)
    key_values = [lots[c].to_numpy() for c in by]
    kept, parts, rows = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        n_base = int((dates[a:b] < np.datetime64(end)).sum())
        row = {c: v[a] for c, v in zip(by, key_values)} | {
            "lots": int(b - a), "baseline_lots": n_base, "monitored_lots": int(b - a) - n_base, "monitored": False, "reason": "",
            "center": np.nan, "signals": 0, "first_signal": pd.NaT}
        if n_base < config.min_baseline_lots:
            row["reason"] = f"only {n_base} lot(s) in the baseline period; {config.min_baseline_lots} are needed"
        elif n_base == b - a:
            row["reason"] = "no lots after the baseline period"
        else:
            columns = _chart_columns(dates[a:b], count[a:b], size[a:b], end, config)
            signal = columns["signal"]
            row.update(monitored=True, center=float(columns["center"][0]), signals=int(signal.sum()),
                       first_signal=dates[a:b][signal][0] if signal.any() else pd.NaT)
            kept.append(np.arange(a, b))
            parts.append(columns)
        rows.append(row)
    if parts:
        index = np.concatenate(kept)
        points = lots.loc[index, by + ["date", "lot_size"]].reset_index(drop=True)
        points = pd.concat([points, pd.DataFrame({name: np.concatenate([p[name] for p in parts]) for name in parts[0]})], axis=1)
    else:
        points = pd.DataFrame()
    series = pd.DataFrame(rows)
    series["first_signal"] = pd.to_datetime(series["first_signal"])
    return MonitorResult(points=points, series=series, baseline_end=end, config=config)


def _log_likelihood(count, size, kind: str):
    """The maximised log-likelihood of a constant rate over a segment (terms that cancel between segments left out)."""
    count, size = np.asarray(count, dtype=float), np.asarray(size, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(size > 0, count / size, 0.0)
        hit = np.where(count > 0, count * np.log(rate), 0.0)
        if kind == "u":
            return hit - count
        miss = np.where(size - count > 0, (size - count) * np.log1p(-np.minimum(rate, 1 - 1e-15)), 0.0)
    return hit + miss


def estimate_change_point(count, size, first: int = 1, last: int | None = None, kind: str = "p") -> dict:
    """Where a single step in the rate most likely happened.

    Tries every split of the lots into "before" and "after" and keeps the one under which the counts are most
    likely (binomial for ``kind="p"``, Poisson for ``"u"``). ``index`` is the first lot of the new rate, searched
    between ``first`` and ``last`` inclusive. Also returns the rate before and after and ``gain``, the
    log-likelihood gained over no change at all. A slow drift is not a step: for one, the estimate lands
    somewhere along the ramp.
    """
    count, size = np.asarray(count, dtype=float), np.asarray(size, dtype=float)
    n = len(count)
    if n < 2:
        raise ValueError("at least two lots are needed to look for a change")
    last = n - 1 if last is None else min(int(last), n - 1)
    first = max(1, int(first))
    if first > last:
        raise ValueError("the search range for the change is empty")
    total_c, total_n = np.cumsum(count), np.cumsum(size)
    split = np.arange(first, last + 1)
    before_c, before_n = total_c[split - 1], total_n[split - 1]
    after_c, after_n = total_c[-1] - before_c, total_n[-1] - before_n
    gain = (_log_likelihood(before_c, before_n, kind) + _log_likelihood(after_c, after_n, kind)
            - _log_likelihood(total_c[-1], total_n[-1], kind))
    best = int(np.argmax(gain))
    return {"index": int(split[best]), "rate_before": float(before_c[best] / before_n[best]),
            "rate_after": float(after_c[best] / after_n[best]), "gain": float(gain[best])}


def _interval(count: float, size: float, kind: str) -> tuple[float, float]:
    return wilson_interval(count, size) if kind == "p" else rate_interval(count, size)


def _episodes(signal: np.ndarray, quiet: int) -> list[tuple[int, int, int]]:
    """Group flagged lots into alerts: a new one starts after more than ``quiet`` lots without a signal."""
    out, where = [], np.flatnonzero(signal)
    if len(where) == 0:
        return out
    start = previous = int(where[0])
    lots = 1
    for i in where[1:]:
        if i - previous > quiet:
            out.append((start, previous, lots))
            start, lots = int(i), 0
        previous, lots = int(i), lots + 1
    out.append((start, previous, lots))
    return out


def alerts(source, config: MonitorConfig | None = None, as_of=None, status: str | None = None) -> pd.DataFrame:
    """The alert list: one row per alert, open alerts first.

    ``source`` is the validated lots table or a ``MonitorResult``. Flagged lots of a series that follow each other
    within ``quiet_lots`` lots form one alert. For each alert:

    - ``rules``: every rule that fired during it; ``first_signal`` and ``last_signal``: when
    - ``change_date``: the estimated start of the change, the most likely single step at or before the first signal
    - ``rate_before`` / ``rate_after`` with 95% intervals, and their ``ratio``
    - ``status``: "open" while a signal fell within the last ``quiet_lots`` lots of the series, else "closed"
    - ``pattern``: "sustained" (two or more flagged lots), "single lot" (one flagged lot, then quiet) or
      "new" (one flagged lot so far, too early to tell)

    ``status="open"`` returns only the open alerts.
    """
    result = source if isinstance(source, MonitorResult) else monitor(source, config, as_of)
    config, by, rows = result.config, list(result.config.by), []
    if not result.points.empty:
        for key, chart in result.points.groupby(by, sort=True):
            signal = chart["signal"].to_numpy()
            if not signal.any():
                continue
            key = key if isinstance(key, tuple) else (key,)
            count, size, dates = chart["count"].to_numpy(), chart["size"].to_numpy(), chart["date"].to_numpy()
            n, origin = len(chart), 0
            for first, last, flagged in _episodes(signal, config.quiet_lots):
                is_open = n - 1 - last < config.quiet_lots
                stop = n - 1 if is_open else last
                change = estimate_change_point(count[origin:stop + 1], size[origin:stop + 1], first=1, last=first - origin,
                                               kind=config.kind)
                at = origin + change["index"]
                before = (count[origin:at].sum(), size[origin:at].sum())
                after = (count[at:stop + 1].sum(), size[at:stop + 1].sum())
                (b_low, b_high), (a_low, a_high) = _interval(*before, config.kind), _interval(*after, config.kind)
                fired = [name for name in config.rules if chart[name].to_numpy()[first:last + 1].any()]
                rate_before, rate_after = before[0] / before[1], after[0] / after[1]
                pattern = "sustained" if flagged >= 2 else "new" if is_open else "single lot"
                label = " / ".join(str(k) for k in key)
                rows.append(dict(zip(by, key)) | {
                    "status": "open" if is_open else "closed", "pattern": pattern,
                    "first_signal": pd.Timestamp(dates[first]), "last_signal": pd.Timestamp(dates[last]), "signal_lots": flagged,
                    "rules": "; ".join(RULE_LABELS[name] for name in fired),
                    "change_date": pd.Timestamp(dates[at]), "lots_since_change": stop - at + 1,
                    "rate_before": rate_before, "before_low": b_low, "before_high": b_high,
                    "rate_after": rate_after, "after_low": a_low, "after_high": a_high,
                    "ratio": rate_after / rate_before if rate_before > 0 else np.nan,
                    "sentence": _sentence(label, fired, pd.Timestamp(dates[first]), pd.Timestamp(dates[at]), rate_before, (b_low, b_high),
                                          rate_after, (a_low, a_high), at - origin, stop - at + 1, pattern, config.kind)})
                origin = last + 1
    out = pd.DataFrame(rows, columns=by + ALERT_COLUMNS)
    for column in ("first_signal", "last_signal", "change_date"):
        out[column] = pd.to_datetime(out[column])
    if not out.empty:
        out = (out.assign(_open=(out["status"] == "open").astype(int))
               .sort_values(["_open", "last_signal", "ratio"], ascending=[False, False, False], kind="stable")
               .drop(columns="_open").reset_index(drop=True))
    if status is not None:
        out = out[out["status"] == status].reset_index(drop=True)
    return out


def _sentence(label, fired, first, change, before, before_ci, after, after_ci, lots_before, lots_after, pattern, kind) -> str:
    unit = (lambda v: f"{v:.2%}") if kind == "p" else (lambda v: f"{v:.4f} defects per unit")
    names = " and ".join(RULE_LABELS[name] for name in fired)
    what = {"sustained": "The rate most likely changed", "new": "If this is the start of a change, it most likely began",
            "single lot": "One lot stood out; the most likely start is"}[pattern]
    return (f"{label}: {names} signalled on {first:%Y-%m-%d}. {what} around {change:%Y-%m-%d}: "
            f"{unit(before)} before (95% interval {unit(before_ci[0])} to {unit(before_ci[1])}, {lots_before} lots) and "
            f"{unit(after)} after ({unit(after_ci[0])} to {unit(after_ci[1])}, {lots_after} lot{'s' if lots_after != 1 else ''}).")
