"""Printable outputs: the incoming quality report and a control-chart page for one series, each a single HTML file."""

from __future__ import annotations

from dataclasses import replace
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from .alerts import RULE_LABELS, MonitorConfig, MonitorResult, alerts, baseline_end, monitor
from .rates import defect_pareto, rate_table, summarise
from .scorecard import CostInputs, cost_of_poor_quality, supplier_scorecard


def pct(x, digits: int = 2) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.{digits}%}"


def whole(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:,.0f}"


def money(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:,.0f}"


def _day(x) -> str:
    return "" if x is None or pd.isna(x) else f"{pd.Timestamp(x):%Y-%m-%d}"


def _rate(x, kind: str = "p") -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"{x:.2%}" if kind == "p" else f"{x:.4f}"


_CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;background:#f6f7f9;color:#1c2430}
main{max-width:1040px;margin:0 auto;padding:32px 16px 64px}
h1{margin:0 0 4px;font-size:26px} h2{margin:34px 0 8px;font-size:19px} h3{margin:20px 0 6px;font-size:15px} p,li{line-height:1.5}
p.note{color:#56627a;font-size:14px;margin:0 0 12px}
.lead{font-size:16px;background:#fff;border:1px solid #dfe3ea;border-left:5px solid #3a6ea5;border-radius:8px;padding:14px 16px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:18px 0}
.kpi{background:#fff;border:1px solid #dfe3ea;border-radius:8px;padding:14px}
.kpi b{display:block;font-size:21px} .kpi span{font-size:13px;color:#56627a}
.scroll{overflow-x:auto;background:#fff;border:1px solid #dfe3ea;border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:7px 10px;text-align:left;border-bottom:1px solid #edf0f4;vertical-align:top}
th{background:#eef1f6;font-weight:600;white-space:nowrap} td.num{text-align:right;white-space:nowrap}
.tag{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;color:#fff;white-space:nowrap}
.caveat{background:#fff8e6;border:1px solid #f0d58a;border-radius:8px;padding:12px 14px;font-size:14px}
.chart{background:#fff;border:1px solid #dfe3ea;border-radius:8px;padding:10px;margin-bottom:10px}
.bar{display:inline-block;height:10px;background:#3a6ea5;border-radius:2px;vertical-align:middle}
@media print{body{background:#fff}}
"""
_TAG = {"open": "#d1495b", "closed": "#9aa5b1", "worsening": "#d1495b", "improving": "#2a9d8f", "steady": "#9aa5b1", "n/a": "#9aa5b1"}
_CAVEAT = ("An alert says that the inspection counts are unlikely under the rate seen in the baseline period. It does not say why, and "
           "it can be wrong: some alerts are false alarms, and small shifts on small samples take many lots to show. The change date "
           "and the before and after rates are estimates. Check the lots before acting on a supplier.")


def _table(df: pd.DataFrame, formats: dict | None = None, empty: str = "Nothing to show.") -> str:
    if df is None or df.empty:
        return f'<p class="note">{escape(empty)}</p>'
    formats = formats or {}
    head = "".join(f"<th>{'' if c == 'bar' else escape(str(c).replace('_', ' '))}</th>" for c in df.columns)
    body = []
    for _, row in df.iterrows():
        cells = []
        for c, v in row.items():
            if c in ("status", "trend"):
                cells.append(f'<td><span class="tag" style="background:{_TAG.get(v, "#9aa5b1")}">{escape(str(v))}</span></td>')
            elif c == "bar":
                cells.append(f'<td><span class="bar" style="width:{max(1.0, 160.0 * float(v)):.0f}px"></span></td>')
            elif c in formats:
                cells.append(f'<td class="num">{escape(formats[c](v))}</td>')
            else:
                cells.append(f"<td>{escape(str(v))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _kpis(items) -> str:
    return '<div class="kpis">' + "".join(f'<div class="kpi"><b>{escape(v)}</b><span>{escape(k)}</span></div>' for k, v in items) + "</div>"


def _page(title: str, subtitle: str, body: str) -> str:
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{escape(title)}</title><style>{_CSS}</style></head><body><main><h1>{escape(title)}</h1>"
            f'<p class="note">{escape(subtitle)}</p>{body}</main></body></html>')


def _axis(values, top: float | None = None) -> tuple[float, list[float]]:
    """A round upper end for an axis that starts at zero, and four tick values."""
    high = float(np.nanmax(values)) if len(values) else 0.0
    high = max(high, top or 0.0)
    if high <= 0:
        high = 1.0
    step = 10 ** np.floor(np.log10(high))
    for m in (1, 2, 2.5, 5, 10):
        if high <= m * step:
            high = m * step
            break
    return high, [high * i / 4 for i in range(5)]


def control_chart_svg(chart: pd.DataFrame, kind: str = "p", width: int = 980, height: int = 260) -> str:
    """An inline SVG control chart: each lot's rate, the fixed centre line, the stepped upper limit and flagged lots."""
    n = len(chart)
    if n < 2:
        return ""
    left, right, top, bottom = 52, 12, 14, 26
    rate, ucl = chart["rate"].to_numpy(dtype=float), chart["ucl"].to_numpy(dtype=float)
    high, ticks = _axis(np.concatenate([rate, ucl]))
    x = lambda i: left + (width - left - right) * i / (n - 1)  # noqa: E731
    y = lambda v: top + (height - top - bottom) * (1 - min(v, high) / high)  # noqa: E731
    label = (lambda v: f"{v:.1%}") if kind == "p" else (lambda v: f"{v:.3f}")
    grid = "".join(f'<line x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#edf0f4"/>'
                   f'<text x="{left - 6}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="#56627a">{label(v)}</text>' for v in ticks)
    base = chart["baseline"].to_numpy(dtype=bool)
    shade = ""
    if base.any() and not base.all():
        edge = (x(int(base.sum()) - 1) + x(int(base.sum()))) / 2
        shade = (f'<rect x="{left}" y="{top}" width="{edge - left:.1f}" height="{height - top - bottom}" fill="#f1f4f8"/>'
                 f'<text x="{left + 6}" y="{top + 12}" font-size="11" fill="#56627a">baseline period</text>')
    center = float(chart["center"].iloc[0])
    half = (x(1) - x(0)) / 2
    steps = " ".join(f"{max(left, x(i) - half):.1f},{y(v):.1f} {min(width - right, x(i) + half):.1f},{y(v):.1f}" for i, v in enumerate(ucl))
    points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(rate))
    signal = chart["signal"].to_numpy(dtype=bool)
    dots = "".join(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="{5 if signal[i] else 2.2}" fill="{"#d1495b" if signal[i] else "#3a6ea5"}"/>'
                   for i, v in enumerate(rate))
    every = max(1, n // 8)
    dates = "".join(f'<text x="{x(i):.1f}" y="{height - 6}" font-size="11" text-anchor="middle" fill="#56627a">{_day(d)}</text>'
                    for i, d in enumerate(chart["date"]) if i % every == 0)
    return (f'<div class="chart"><svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Control chart">'
            f'{shade}{grid}<line x1="{left}" x2="{width - right}" y1="{y(center):.1f}" y2="{y(center):.1f}" stroke="#2a9d8f" stroke-width="1.5"/>'
            f'<polyline points="{steps}" fill="none" stroke="#e9a23b" stroke-width="1.5" stroke-dasharray="5 3"/>'
            f'<polyline points="{points}" fill="none" stroke="#3a6ea5" stroke-width="1.3"/>{dots}{dates}</svg></div>')


def _trend_svg(months, values, width: int = 980, height: int = 180) -> str:
    """A small inline SVG line chart of PPM by month."""
    months, values = list(months), [float(v) for v in values]
    if len(values) < 2:
        return ""
    left, right, top, bottom = 52, 12, 10, 24
    high, ticks = _axis(np.array(values))
    x = lambda i: left + (width - left - right) * i / (len(values) - 1)  # noqa: E731
    y = lambda v: top + (height - top - bottom) * (1 - v / high)  # noqa: E731
    grid = "".join(f'<line x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#edf0f4"/>'
                   f'<text x="{left - 6}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end" fill="#56627a">{v:,.0f}</text>' for v in ticks)
    points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    every = max(1, len(months) // 8)
    labels = "".join(f'<text x="{x(i):.1f}" y="{height - 6}" font-size="11" text-anchor="middle" fill="#56627a">{pd.Timestamp(m):%b %Y}</text>'
                     for i, m in enumerate(months) if i % every == 0)
    return (f'<div class="chart"><svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="PPM by month">'
            f'{grid}<polyline points="{points}" fill="none" stroke="#3a6ea5" stroke-width="2"/>{labels}</svg></div>')


def headline(lots: pd.DataFrame, result: MonitorResult, alert_table: pd.DataFrame | None = None) -> str:
    """One sentence on where things stand: open alerts, how many suppliers they touch, and the overall PPM."""
    alert_table = alerts(result) if alert_table is None else alert_table
    open_alerts = alert_table[alert_table["status"] == "open"]
    total = summarise(lots)
    covered = int(result.series["monitored"].sum())
    by = list(result.config.by)
    where = f" across {open_alerts[by[0]].nunique()} {by[0]}{'s' if open_alerts[by[0]].nunique() != 1 else ''}" if len(open_alerts) else ""
    sustained = int((open_alerts["pattern"] == "sustained").sum())
    detail = f" ({sustained} with more than one flagged lot)" if len(open_alerts) else ""
    return (f"{len(open_alerts)} open alert{'s' if len(open_alerts) != 1 else ''}{where}{detail} on {covered} monitored series. "
            f"Overall {total['ppm']:,.0f} defective parts per million over {int(total['lots']):,} lots and "
            f"{int(total['inspected']):,} units inspected, up to {lots['date'].max():%Y-%m-%d}.")


def _alert_view(alert_table: pd.DataFrame, by: list[str], kind: str) -> pd.DataFrame:
    view = alert_table[by + ["status", "pattern", "first_signal", "rules", "change_date", "rate_before", "rate_after", "ratio"]].copy()
    view["first_signal"], view["change_date"] = view["first_signal"].map(_day), view["change_date"].map(_day)
    view["rate_after"] = [f"{_rate(a, kind)} ({_rate(lo, kind)} to {_rate(hi, kind)})"
                          for a, lo, hi in zip(alert_table["rate_after"], alert_table["after_low"], alert_table["after_high"])]
    view["rate_before"] = [f"{_rate(a, kind)} ({_rate(lo, kind)} to {_rate(hi, kind)})"
                           for a, lo, hi in zip(alert_table["rate_before"], alert_table["before_low"], alert_table["before_high"])]
    return view.rename(columns={"change_date": "change_began", "rate_before": "rate_before (95% interval)",
                                "rate_after": "rate_after (95% interval)"})


def build_report(lots: pd.DataFrame, config: MonitorConfig | None = None, costs: CostInputs | None = None, note: str = "",
                 charts: int = 3) -> str:
    """The incoming quality report as one HTML page.

    Open alerts with the rule that fired, the estimated start of the change and the rate before and after; control
    charts for the first ``charts`` open alerts; the supplier scorecard; PPM by month; the defect Pareto; and, when
    unit costs are given, the cost-of-poor-quality estimate.
    """
    result = monitor(lots, config)
    config, by, kind = result.config, list(result.config.by), result.config.kind
    found = alerts(result)
    open_alerts = found[found["status"] == "open"]
    total = summarise(lots)
    body = [f'<p class="lead">{escape(headline(lots, result, found))}</p>']
    body.append(_kpis([("Lots inspected", whole(total["lots"])), ("Units inspected", whole(total["inspected"])),
                       ("Defective PPM", whole(total["ppm"])), ("Lot rejection rate", pct(total["rejection_rate"], 1)),
                       ("Open alerts", str(len(open_alerts))), ("Series monitored", f"{int(result.series['monitored'].sum())} of {len(result.series)}")]))

    body.append("<h2>Open alerts</h2>")
    body.append(f'<p class="note">Limits come from lots before {_day(result.baseline_end)}. Rules in use: '
                f'{escape(", ".join(RULE_LABELS[r] for r in config.rules))}. An alert stays open while a lot was flagged within the last '
                f'{config.quiet_lots} lots of its series.</p>')
    body.append(_table(_alert_view(open_alerts, by, kind), {"ratio": lambda v: "n/a" if pd.isna(v) else f"{v:.1f}x"},
                       empty="No open alerts."))
    for _, row in open_alerts.head(max(0, charts)).iterrows():
        key = [row[c] for c in by]
        body.append(f"<h3>{escape(' / '.join(str(k) for k in key))}</h3><p>{escape(row['sentence'])}</p>")
        body.append(control_chart_svg(result.chart(*key), kind))
    closed = found[found["status"] == "closed"]
    if len(closed):
        body.append(f'<p class="note">{len(closed)} earlier alert(s) have closed: no lot was flagged in the last {config.quiet_lots} lots '
                    "of those series.</p>")

    body.append("<h2>Supplier scorecard</h2>")
    card = supplier_scorecard(lots, result=result)
    body.append('<p class="note">Worst first: open alerts, then PPM. Trend compares the last three months with the three before.</p>')
    body.append(_table(card[["supplier", "parts", "lots", "inspected", "ppm", "lot_rejection_rate", "open_alerts", "ppm_recent", "ppm_prior", "trend"]],
                       {"lots": whole, "inspected": whole, "ppm": whole, "lot_rejection_rate": lambda v: pct(v, 1), "ppm_recent": whole,
                        "ppm_prior": whole}))

    monthly = rate_table(lots, by="month")
    body.append("<h2>Defective PPM by month</h2>" + _trend_svg(monthly["month"], monthly["ppm"]))

    pareto = defect_pareto(lots)
    if len(pareto):
        body.append("<h2>Defect Pareto</h2>")
        body.append('<p class="note">Defectives counted under the main defect type recorded for each lot.</p>')
        body.append(_table(pareto.assign(bar=pareto["share"])[["defect_type", "lots", "defectives", "share", "cumulative_share", "bar"]],
                           {"lots": whole, "defectives": whole, "share": lambda v: pct(v, 1), "cumulative_share": lambda v: pct(v, 1)}))

    if costs is not None:
        cost = cost_of_poor_quality(lots, costs)
        body.append("<h2>Cost of poor quality (estimate)</h2>")
        body.append(f'<p class="note">An estimate from the unit costs supplied: {money(costs.defective_unit)} per defective unit found, '
                    f"{money(costs.rejected_lot)} per rejected lot, {money(costs.escaped_unit)} per defective unit that escapes. "
                    f"Total {money(cost['total_cost'].sum())}. Escapes are estimated, not counted.</p>")
        body.append(_table(cost.head(15), {c: money for c in cost.columns if c != "supplier"}))

    skipped = result.series[~result.series["monitored"]]
    if len(skipped):
        body.append(f'<p class="note">{len(skipped)} series are not monitored because they have too few lots in the baseline period '
                    "or none after it. They still count in the scorecard and the Pareto.</p>")
    body.append(f'<h2>Reading this report</h2><p class="caveat">{escape(_CAVEAT)}</p>')
    subtitle = f"Lots from {_day(lots['date'].min())} to {_day(lots['date'].max())}." + (f" {note}" if note else "")
    return _page("Incoming quality report", subtitle, "".join(body))


def build_chart_page(lots: pd.DataFrame, supplier: str | None = None, part: str | None = None, config: MonitorConfig | None = None,
                     note: str = "") -> str:
    """A control-chart page for one series as HTML: the chart, the flagged lots, and any alerts in words.

    Give the supplier and part for a supplier-part series; with ``config.by`` set to one of them, give only that one.
    """
    config = config or MonitorConfig()
    key = [{"supplier": supplier, "part": part}[c] for c in config.by]
    if any(k is None for k in key):
        raise ValueError(f"give a value for: {', '.join(config.by)}")
    mask = np.ones(len(lots), dtype=bool)
    for column, value in zip(config.by, key):
        mask &= (lots[column] == value).to_numpy()
    label = " / ".join(str(k) for k in key)
    if not mask.any():
        raise ValueError(f"no lots for {label}")
    result = monitor(lots[mask], replace(config, baseline_end=baseline_end(lots, config)))
    status = result.series.iloc[0]
    if not status["monitored"]:
        raise ValueError(f"{label} is not monitored: {status['reason']}")
    chart, kind = result.chart(*key), config.kind
    found = alerts(result)
    live = chart[~chart["baseline"]]
    body = [_kpis([("Lots", str(len(chart))), ("Baseline lots", str(int(chart["baseline"].sum()))),
                   ("Baseline rate" if kind == "p" else "Baseline defects per unit", _rate(status["center"], kind)),
                   ("Rate since the baseline", _rate(live["count"].sum() / live["size"].sum(), kind)),
                   ("Flagged lots", str(int(chart["signal"].sum()))), ("Open alerts", str(int((found["status"] == "open").sum())))])]
    body.append("<h2>" + ("Share defective by lot (p-chart)" if kind == "p" else "Defects per unit by lot (u-chart)") + "</h2>")
    body.append('<p class="note">Green: the centre line, fixed from the baseline period. Dashed: the 3-sigma upper limit, which moves with '
                "each lot's sample size. Red: flagged lots.</p>")
    body.append(control_chart_svg(chart, kind))
    body.append("<h2>Alerts</h2>")
    body.append("".join(f"<p>{escape(s)}</p>" for s in found["sentence"]) if len(found) else '<p class="note">No alerts on this series.</p>')
    flagged = chart[chart["signal"]][["date", "size", "count", "rate", "ucl", "z", "tail_prob", "cusum_value", "rules_fired"]].copy()
    flagged["date"] = flagged["date"].map(_day)
    body.append("<h2>Flagged lots</h2>")
    body.append(_table(flagged.rename(columns={"size": "sample_size", "count": "defectives" if kind == "p" else "defects", "ucl": "upper_limit",
                                               "tail_prob": "chance_if_unchanged"}),
                       {"sample_size": whole, "defectives": whole, "defects": whole, "rate": lambda v: _rate(v, kind),
                        "upper_limit": lambda v: _rate(v, kind), "z": lambda v: f"{v:.1f}", "chance_if_unchanged": lambda v: f"{v:.5f}",
                        "cusum_value": lambda v: f"{v:.1f}"}, empty="No lots were flagged."))
    body.append(f'<h2>Reading this page</h2><p class="caveat">{escape(_CAVEAT)}</p>')
    return _page(f"Control chart: {label}", f"Lots from {_day(chart['date'].min())} to {_day(chart['date'].max())}; limits from lots before "
                 f"{_day(result.baseline_end)}." + (f" {note}" if note else ""), "".join(body))


def write_html(html: str, path) -> Path:
    """Write a report to a file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
