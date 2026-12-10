"""SupplyLens Quality Monitor dashboard. Run with:  streamlit run app.py"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

# Let the app run straight from a checkout (for example on Streamlit Community
# Cloud) without the package being installed first.
_SRC = _Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import quality_monitor as qm
from quality_monitor import evaluate as ev

st.set_page_config(page_title="Quality Monitor", layout="wide")

RED, AMBER, GREEN, BLUE, GREY = "#d1495b", "#e9a23b", "#2a9d8f", "#3a6ea5", "#9aa5b1"
TREND_COLORS = {"worsening": RED, "improving": GREEN, "steady": GREY, "n/a": GREY}
PCT = st.column_config.NumberColumn(format="%.2f%%")
PPM = st.column_config.NumberColumn(format="%.0f")
DAY = st.column_config.DateColumn(format="YYYY-MM-DD")
SIMULATED = "Simulated data: the suppliers, parts and every count are made up."
PAGES = ["Overview and alerts", "Supplier scorecard", "Control chart", "Defect Pareto", "Sampling plan", "Method and limits"]


def show(fig: go.Figure, height: int = 340, **kwargs):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend_title_text="")
    return st.plotly_chart(fig, width="stretch", **kwargs)


def vline(fig: go.Figure, x, color: str = GREY, dash: str = "dot") -> None:
    """A vertical line at a date, drawn as a shape so it works on a date axis."""
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, xref="x", yref="paper", line=dict(color=color, dash=dash, width=1.5))


@st.cache_resource(show_spinner="Simulating inspection lots...")
def sample_data() -> qm.SampleData:
    return qm.generate_sample_data()


def data_key(lots: pd.DataFrame) -> tuple:
    return (len(lots), int(pd.util.hash_pandas_object(lots[["date", "supplier", "part", "sample_size", "defectives"]]).sum()))


@st.cache_resource(max_entries=6, show_spinner="Charting every series...")
def run_monitor(key: tuple, config: qm.MonitorConfig, _lots: pd.DataFrame) -> tuple:
    result = qm.monitor(_lots, config)
    return result, qm.alerts(result)


@st.cache_data(max_entries=3, show_spinner="Measuring the methods on the simulated data...")
def measured(key: tuple, config: qm.MonitorConfig) -> tuple:
    sample = sample_data()
    outcomes = ev.series_outcomes(sample, config)
    return (ev.detection_performance(outcomes=outcomes), ev.detection_by_size(outcomes), ev.detection_by_expected_count(outcomes),
            ev.summary(sample, config))


def as_percent(frame: pd.DataFrame, columns) -> pd.DataFrame:
    """Shares as percentages for display."""
    out = frame.copy()
    for column in columns:
        if column in out.columns:
            out[column] = out[column] * 100.0
    return out


# ------------------------------------------------------------------- sidebar
st.sidebar.title("Quality Monitor")
st.sidebar.caption("Incoming inspection: charts, alerts, scorecard")
page = st.sidebar.radio("View", PAGES)

with st.sidebar.expander("Your own data"):
    st.caption("A CSV with one row per inspected lot: date, supplier, part, lot_size, sample_size, defectives, and optionally "
               "defects, defect_type, disposition (accept or reject).")
    upload = st.file_uploader("Inspection lots (CSV)", type="csv")
problem = ""
if upload is not None:
    try:
        lots, is_sample = qm.validate_lots(pd.read_csv(upload)), False
    except (qm.SchemaError, ValueError, pd.errors.ParserError) as exc:
        problem, lots, is_sample = str(exc), sample_data().lots, True
else:
    lots, is_sample = sample_data().lots, True
if problem:
    st.sidebar.error(f"The file was not loaded: {problem}. Showing the simulated data instead.")
elif is_sample:
    st.sidebar.info("Using simulated inspection lots. Load your own under **Your own data**.")

first_day, last_day = lots["date"].min().date(), lots["date"].max().date()
with st.sidebar.expander("Monitor settings"):
    base_end = st.date_input("Baseline ends", value=qm.baseline_end(lots).date(), min_value=first_day, max_value=last_day,
                             help="Lots before this date set each series' centre line and limits. Later lots are judged against them.")
    rules = st.multiselect("Rules that raise an alert", list(qm.RULES), default=list(qm.DEFAULT_RULES), format_func=qm.RULE_LABELS.get)
    kind = st.radio("Chart", ["p", "u"], format_func={"p": "Share defective (p)", "u": "Defects per unit (u)"}.get, horizontal=True)
    cusum_k = st.slider("CUSUM slack k (sigmas)", 0.25, 1.5, 0.75, 0.25)
    cusum_h = st.slider("CUSUM limit h (sigmas)", 3.0, 10.0, 6.0, 0.5)
    min_lots = st.slider("Baseline lots needed", 3, 20, 8)
if not rules:
    st.sidebar.warning("No rule chosen; using the defaults.")
    rules = list(qm.DEFAULT_RULES)
config = qm.MonitorConfig(baseline_end=str(base_end), rules=tuple(rules), kind=kind, cusum_k=cusum_k, cusum_h=cusum_h,
                          min_baseline_lots=min_lots)
key = data_key(lots)
result, found = run_monitor(key, config, lots)
open_alerts = found[found["status"] == "open"]
note = SIMULATED if is_sample else ""
rate_name = "Share defective" if kind == "p" else "Defects per unit"
st.sidebar.caption(f"{len(lots):,} lots, {lots['supplier'].nunique()} suppliers, {len(result.series)} supplier-part series, "
                   f"{first_day} to {last_day}.")

# ======================================================= OVERVIEW AND ALERTS
if page == "Overview and alerts":
    st.title("Incoming quality: overview")
    st.info(qm.headline(lots, result, found) + (f" {SIMULATED}" if is_sample else ""))
    total = qm.summarise(lots)
    k = st.columns(5)
    k[0].metric("Lots inspected", f"{int(total['lots']):,}")
    k[1].metric("Defective PPM", f"{total['ppm']:,.0f}")
    k[2].metric("Lot rejection rate", "n/a" if pd.isna(total["rejection_rate"]) else f"{total['rejection_rate']:.1%}")
    k[3].metric("Open alerts", len(open_alerts), f"{open_alerts['supplier'].nunique()} suppliers", delta_color="off")
    k[4].metric("Series monitored", f"{int(result.series['monitored'].sum())} of {len(result.series)}",
                help="A series needs enough lots in the baseline period and at least one lot after it.")

    left, right = st.columns(2)
    with left:
        monthly = qm.rate_table(lots, "month")
        fig = go.Figure(go.Scatter(x=monthly["month"], y=monthly["ppm"], mode="lines+markers", line=dict(color=BLUE)))
        vline(fig, result.baseline_end)
        fig.update_layout(yaxis_title="Defective PPM", yaxis_rangemode="tozero")
        show(fig, 320)
        st.caption("Defective parts per million inspected, by month. The dotted line is the end of the baseline period.")
    with right:
        if len(found):
            started = found.assign(month=found["first_signal"].dt.to_period("M").dt.to_timestamp()).groupby(["month", "status"]).size()
            started = started.unstack(fill_value=0).reindex(columns=["open", "closed"], fill_value=0)
            fig = go.Figure([go.Bar(x=started.index, y=started["open"], name="still open", marker_color=RED),
                             go.Bar(x=started.index, y=started["closed"], name="closed", marker_color=GREY)])
            fig.update_layout(barmode="stack", yaxis_title="Alerts first raised", legend=dict(orientation="h", y=-0.2))
            show(fig, 320)
            st.caption("Alerts by the month they were first raised.")
        else:
            st.info("No alerts were raised.")

    st.subheader("Open alerts")
    st.caption(f"Limits from lots before {result.baseline_end:%Y-%m-%d}. Rules: {', '.join(qm.RULE_LABELS[r] for r in config.rules)}. "
               f"An alert stays open while a lot was flagged within the last {config.quiet_lots} lots of its series. Click a row for the detail.")
    if open_alerts.empty:
        st.success("No open alerts.")
    else:
        columns = ["supplier", "part", "pattern", "first_signal", "rules", "change_date", "rate_before", "rate_after", "after_low",
                   "after_high", "ratio"]
        shares = ["rate_before", "rate_after", "after_low", "after_high"] if kind == "p" else []
        rate_column = PCT if kind == "p" else st.column_config.NumberColumn(format="%.4f")
        event = st.dataframe(as_percent(open_alerts[columns], shares), hide_index=True, on_select="rerun", selection_mode="single-row",
                             key="alert_table", column_config={
            "first_signal": DAY, "change_date": st.column_config.DateColumn("Change began (estimate)", format="YYYY-MM-DD"),
            "rate_before": rate_column, "rate_after": rate_column, "after_low": rate_column, "after_high": rate_column,
            "ratio": st.column_config.NumberColumn("After / before", format="%.1fx")})
        chosen = open_alerts.iloc[event.selection.rows[0] if event.selection.rows else 0]
        st.markdown(f"**{chosen['supplier']} / {chosen['part']}.** {chosen['sentence'].split(': ', 1)[1]}")
        st.caption("The chart for this series is on the Control chart view.")
    closed = found[found["status"] == "closed"]
    if len(closed):
        with st.expander(f"{len(closed)} closed alert(s)"):
            st.dataframe(closed[["supplier", "part", "pattern", "first_signal", "last_signal", "rules", "rate_before", "rate_after"]],
                         hide_index=True, column_config={"first_signal": DAY, "last_signal": DAY})
    skipped = result.series[~result.series["monitored"]]
    if len(skipped):
        with st.expander(f"{len(skipped)} series not monitored"):
            st.dataframe(skipped[["supplier", "part", "lots", "baseline_lots", "reason"]], hide_index=True)

    st.subheader("Take it with you")
    d = st.columns(2)
    d[0].download_button("Quality report (HTML)", qm.build_report(lots, config, note=note), "quality_report.html", "text/html",
                         width="stretch", type="primary")
    d[1].download_button("Alerts (CSV)", found.to_csv(index=False), "alerts.csv", "text/csv", width="stretch")

# ========================================================= SUPPLIER SCORECARD
elif page == "Supplier scorecard":
    st.title("Supplier scorecard")
    card = qm.supplier_scorecard(lots, result=result)
    worsening = int((card["trend"] == "worsening").sum())
    st.info(f"{len(card)} suppliers, {int((card['open_alerts'] > 0).sum())} with an open alert and {worsening} whose defect rate over the "
            f"last three months is clearly above the three before." + (f" {SIMULATED}" if is_sample else ""))
    top = card.sort_values("ppm", ascending=False).head(20)
    fig = go.Figure(go.Bar(x=top["ppm"], y=top["supplier"], orientation="h",
                           marker_color=[RED if a > 0 else BLUE for a in top["open_alerts"]],
                           customdata=top[["open_alerts", "trend"]],
                           hovertemplate="%{y}: %{x:,.0f} PPM, %{customdata[0]} open alert(s), %{customdata[1]}<extra></extra>"))
    fig.update_layout(xaxis_title="Defective PPM (red: has an open alert)")
    fig.update_yaxes(autorange="reversed")
    show(fig, 460)

    st.caption("Worst first: open alerts, then PPM. Trend compares the last three months with the three before; it says "
               "'worsening' or 'improving' only when the two differ by at least two standard errors. No overall grade is given.")
    st.dataframe(as_percent(card.drop(columns=["trend_z", "defectives", "rejected_lots"]), ["lot_rejection_rate"]), hide_index=True, column_config={
        "ppm": PPM, "ppm_recent": st.column_config.NumberColumn("PPM, last 3 months", format="%.0f"),
        "ppm_prior": st.column_config.NumberColumn("PPM, 3 months before", format="%.0f"),
        "lot_rejection_rate": st.column_config.NumberColumn("Lot rejection rate", format="%.1f%%"),
        "inspected": st.column_config.NumberColumn("Units inspected", format="localized")})

    st.subheader("One supplier")
    supplier = st.selectbox("Supplier", list(card["supplier"]), help="Listed worst first")
    mine = lots[lots["supplier"] == supplier]
    left, right = st.columns(2)
    with left:
        monthly = qm.rate_table(mine, "month")
        fig = go.Figure(go.Bar(x=monthly["month"], y=monthly["ppm"], marker_color=BLUE))
        fig.update_layout(yaxis_title="Defective PPM")
        show(fig, 300)
    with right:
        parts = qm.rate_table(mine, "part").sort_values("ppm", ascending=False)
        st.dataframe(as_percent(parts[["part", "lots", "inspected", "ppm", "rejection_rate"]], ["rejection_rate"]), hide_index=True,
                     height=300, column_config={"ppm": PPM, "rejection_rate": st.column_config.NumberColumn("Lot rejection rate", format="%.1f%%")})
    for sentence in open_alerts.loc[open_alerts["supplier"] == supplier, "sentence"]:
        st.markdown(f"- {sentence}")

    st.subheader("Cost of poor quality (estimate)")
    st.caption("Enter your own unit costs. The estimate adds defectives found, rejected lots, and the defectives estimated to have "
               "passed in the uninspected part of accepted lots. It leaves out line stoppages, warranty and lost sales.")
    c = st.columns(3)
    unit = c[0].number_input("Cost per defective unit found", min_value=0.0, value=0.0, step=1.0)
    lot = c[1].number_input("Cost per rejected lot", min_value=0.0, value=0.0, step=50.0)
    escaped = c[2].number_input("Cost per defective unit that escapes", min_value=0.0, value=0.0, step=5.0)
    if unit + lot + escaped > 0:
        cost = qm.cost_of_poor_quality(lots, qm.CostInputs(unit, lot, escaped))
        st.metric("Estimated total", f"{cost['total_cost'].sum():,.0f}", help="In the currency of the unit costs you entered")
        st.dataframe(cost, hide_index=True, column_config={c_: st.column_config.NumberColumn(format="localized") for c_ in cost.columns if c_ != "supplier"})
    else:
        st.info("No costs entered, so no estimate is shown.")

# ============================================================== CONTROL CHART
elif page == "Control chart":
    st.title("Control chart")
    covered = result.series[result.series["monitored"]]
    if covered.empty:
        st.warning("No series has enough baseline lots to chart. Move the end of the baseline or lower the lots needed.")
        st.stop()
    alerting = set(zip(open_alerts["supplier"], open_alerts["part"]))
    c = st.columns(2)
    suppliers = sorted(covered["supplier"].unique(), key=lambda s: (-sum(1 for a in alerting if a[0] == s), s))
    supplier = c[0].selectbox("Supplier", suppliers, help="Suppliers with open alerts come first")
    parts = sorted(covered.loc[covered["supplier"] == supplier, "part"], key=lambda p: ((supplier, p) not in alerting, p))
    part = c[1].selectbox("Part", parts, format_func=lambda p: f"{p} (open alert)" if (supplier, p) in alerting else p)
    chart = result.chart(supplier, part)
    live = chart[~chart["baseline"]]
    mine = found[(found["supplier"] == supplier) & (found["part"] == part)]
    if len(mine):
        for sentence in mine["sentence"]:
            st.info(sentence.split(": ", 1)[1])
    else:
        st.success("No rule has fired on this series since the baseline.")

    k = st.columns(5)
    fmt = (lambda v: f"{v:.2%}") if kind == "p" else (lambda v: f"{v:.4f}")
    k[0].metric("Lots", len(chart), f"{int(chart['baseline'].sum())} in the baseline", delta_color="off")
    k[1].metric(f"Baseline {rate_name.lower()}", fmt(chart["center"].iloc[0]))
    k[2].metric("Since the baseline", fmt(live["count"].sum() / live["size"].sum()))
    k[3].metric("Flagged lots", int(chart["signal"].sum()))
    k[4].metric("Median sample size", f"{chart['size'].median():,.0f}",
                help=f"About {chart['center'].iloc[0] * chart['size'].median():.1f} expected per sample at the baseline rate")

    flagged = chart[chart["signal"]]
    fig = go.Figure()
    fig.add_shape(type="rect", x0=chart["date"].min(), x1=result.baseline_end, y0=0, y1=1, xref="x", yref="paper", fillcolor=GREY,
                  opacity=0.12, line_width=0)
    fig.add_annotation(x=chart["date"].min(), y=1, xref="x", yref="paper", text="baseline period", showarrow=False, xanchor="left",
                       yanchor="top", font=dict(color="#56627a", size=11))
    fig.add_trace(go.Scatter(x=chart["date"], y=chart["ucl"], name="upper limit (3 sigma)", mode="lines", line=dict(color=AMBER, dash="dash", shape="hvh")))
    fig.add_trace(go.Scatter(x=chart["date"], y=chart["lcl"], name="lower limit", mode="lines", line=dict(color=AMBER, dash="dot", shape="hvh")))
    fig.add_trace(go.Scatter(x=chart["date"], y=chart["center"], name="centre line", mode="lines", line=dict(color=GREEN)))
    fig.add_trace(go.Scatter(x=chart["date"], y=chart["rate"], name="lot", mode="lines+markers", line=dict(color=BLUE, width=1),
                             customdata=chart[["count", "size"]], hovertemplate="%{x|%Y-%m-%d}: %{customdata[0]:.0f} in %{customdata[1]:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=flagged["date"], y=flagged["rate"], name="flagged", mode="markers", marker=dict(color=RED, size=11),
                             text=flagged["rules_fired"], hovertemplate="%{x|%Y-%m-%d}: %{text}<extra></extra>"))
    for date in mine["change_date"]:
        vline(fig, date, RED)
    fig.update_layout(yaxis_title=rate_name, yaxis_tickformat=".1%" if kind == "p" else ".3f", legend=dict(orientation="h", y=-0.15))
    show(fig, 420)
    st.caption("The centre line and limits are fixed from the baseline period; the limits move with each lot's sample size. "
               "Red dotted line: the estimated start of the change.")

    left, right = st.columns(2)
    with left:
        fig = go.Figure([go.Scatter(x=live["date"], y=live["cusum_value"], mode="lines+markers", line=dict(color=BLUE), name="CUSUM")])
        fig.add_hline(y=config.cusum_h, line_dash="dash", line_color=AMBER)
        fig.update_layout(yaxis_title="CUSUM (sigmas)", showlegend=False)
        show(fig, 280)
        st.caption(f"CUSUM of the standardized rates, slack {config.cusum_k}; it signals above {config.cusum_h}.")
    with right:
        fig = go.Figure([go.Scatter(x=live["date"], y=live["ewma_value"], mode="lines+markers", line=dict(color=BLUE), name="EWMA"),
                         go.Scatter(x=live["date"], y=live["ewma_limit"], mode="lines", line=dict(color=AMBER, dash="dash"), name="limit")])
        fig.update_layout(yaxis_title="EWMA (sigmas)", showlegend=False)
        show(fig, 280)
        st.caption(f"EWMA of the standardized rates, weight {config.ewma_lambda} on the latest lot, limit {config.ewma_width} of its own sigmas.")

    st.subheader("Flagged lots")
    if flagged.empty:
        st.caption("None.")
    else:
        table = flagged[["date", "size", "count", "rate", "ucl", "z", "tail_prob", "cusum_value", "rules_fired"]]
        st.dataframe(table, hide_index=True, column_config={
            "date": DAY, "size": "Sample size", "count": "Defectives" if kind == "p" else "Defects",
            "rate": st.column_config.NumberColumn(rate_name, format="%.4f"), "ucl": st.column_config.NumberColumn("Upper limit", format="%.4f"),
            "z": st.column_config.NumberColumn("Sigmas out", format="%.1f"),
            "tail_prob": st.column_config.NumberColumn("Chance if unchanged", format="%.5f"),
            "cusum_value": st.column_config.NumberColumn("CUSUM", format="%.1f"), "rules_fired": "Rules"})
    st.download_button("This chart as a page (HTML)", qm.build_chart_page(lots, supplier, part, config, note=note),
                       f"control_chart_{supplier}_{part}.html".replace(" ", "_"), "text/html")

# =============================================================== DEFECT PARETO
elif page == "Defect Pareto":
    st.title("Defect Pareto")
    c = st.columns(2)
    supplier = c[0].selectbox("Supplier", ["All suppliers"] + sorted(lots["supplier"].unique()))
    scope = lots if supplier == "All suppliers" else lots[lots["supplier"] == supplier]
    part = c[1].selectbox("Part", ["All parts"] + sorted(scope["part"].unique()))
    pareto = qm.defect_pareto(lots, None if supplier == "All suppliers" else supplier, None if part == "All parts" else part)
    if pareto.empty:
        st.info("No defectives recorded for this selection.")
        st.stop()
    lead = pareto.iloc[0]
    few = int((pareto["cumulative_share"] < 0.8).sum()) + 1
    st.info(f"{int(pareto['defectives'].sum()):,} defectives. The most common type, {lead['defect_type']}, accounts for {lead['share']:.0%}; "
            f"the top {few} of {len(pareto)} types cover {pareto['cumulative_share'].iloc[few - 1]:.0%}." + (f" {SIMULATED}" if is_sample else ""))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=pareto["defect_type"], y=pareto["defectives"], name="defectives", marker_color=BLUE))
    fig.add_trace(go.Scatter(x=pareto["defect_type"], y=pareto["cumulative_share"], name="running share", yaxis="y2", mode="lines+markers",
                             line=dict(color=AMBER)))
    fig.update_layout(yaxis_title="Defectives", yaxis2=dict(overlaying="y", side="right", tickformat=".0%", range=[0, 1.05], showgrid=False),
                      legend=dict(orientation="h", y=-0.3))
    show(fig, 420)
    st.caption("Each lot's defectives are counted under the main defect type recorded for that lot.")
    st.dataframe(as_percent(pareto, ["share", "cumulative_share"]), hide_index=True, column_config={
        "share": st.column_config.NumberColumn(format="%.1f%%"), "cumulative_share": st.column_config.NumberColumn("Running share", format="%.1f%%")})

    since = scope if part == "All parts" else scope[scope["part"] == part]
    recent = since[since["date"] > since["date"].max() - pd.DateOffset(months=3)]
    if len(recent) and recent["defectives"].sum():
        st.subheader("Last three months against all lots")
        both = qm.defect_pareto(recent)[["defect_type", "share"]].merge(pareto[["defect_type", "share"]], on="defect_type", how="outer",
                                                                        suffixes=("_recent", "_all")).fillna(0.0)
        both = both.sort_values("share_recent", ascending=False)
        fig = go.Figure([go.Bar(x=both["defect_type"], y=both["share_recent"], name="last three months", marker_color=RED),
                         go.Bar(x=both["defect_type"], y=both["share_all"], name="all lots", marker_color=GREY)])
        fig.update_layout(barmode="group", yaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.3))
        show(fig, 340)
        st.caption("A type that takes a larger share recently than over the whole period is a place to look first.")

# =============================================================== SAMPLING PLAN
elif page == "Sampling plan":
    st.title("Sampling-plan calculator")
    st.caption("A single-sampling plan (n, c): inspect n units and accept the lot if at most c are defective. Everything here is "
               "computed from the binomial distribution. No plan is taken from any standard's tables, and a plan found here is "
               "not a plan to any standard.")
    mode = st.radio("What do you want to do?", ["Find the smallest plan for my risks", "Check a plan I already use"], horizontal=True)
    c = st.columns(4)
    aql = c[0].number_input("Acceptable share defective (AQL), %", 0.01, 50.0, 1.0, 0.1) / 100
    ltpd = c[1].number_input("Share defective to keep out (LTPD), %", 0.02, 99.0, 6.0, 0.5) / 100
    if aql >= ltpd:
        st.error("The share to keep out must be larger than the acceptable share.")
        st.stop()
    if mode.startswith("Find"):
        alpha = c[2].number_input("Producer's risk, %", 0.1, 50.0, 5.0, 0.5, help="Largest chance of rejecting a lot at the AQL") / 100
        beta = c[3].number_input("Consumer's risk, %", 0.1, 50.0, 10.0, 0.5, help="Largest chance of accepting a lot at the LTPD") / 100
        try:
            plan = qm.find_plan(aql, ltpd, alpha, beta)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        st.info(f"Smallest plan meeting both risks: inspect **n = {plan['n']}** units and accept the lot if at most **c = {plan['c']}** "
                f"are defective.")
    else:
        n = int(c[2].number_input("Sample size n", 1, 20000, 80, 1))
        accept = int(c[3].number_input("Acceptance number c", 0, n, min(2, n), 1))
        plan = qm.plan_risks(n, accept, aql, ltpd)
    k = st.columns(4)
    k[0].metric("Sample size n", plan["n"])
    k[1].metric("Acceptance number c", plan["c"])
    k[2].metric("Producer's risk", f"{plan['producer_risk']:.1%}", f"lot at {aql:.2%} rejected", delta_color="off")
    k[3].metric("Consumer's risk", f"{plan['consumer_risk']:.1%}", f"lot at {ltpd:.2%} accepted", delta_color="off")

    curve = qm.oc_curve(plan["n"], plan["c"])
    fig = go.Figure(go.Scatter(x=curve["defect_rate"], y=curve["p_accept"], mode="lines", line=dict(color=BLUE), name="computed"))
    fig.add_trace(go.Scatter(x=[aql, ltpd], y=[plan["accept_at_aql"], plan["consumer_risk"]], mode="markers+text", marker=dict(color=RED, size=10),
                             text=["AQL", "LTPD"], textposition="top right", name="your two levels"))
    if st.checkbox("Check against a simulation of 5,000 lots per point"):
        points = curve.iloc[::6]
        simulated = [qm.simulate_acceptance(plan["n"], plan["c"], p, 5000, rng=i) for i, p in enumerate(points["defect_rate"])]
        fig.add_trace(go.Scatter(x=points["defect_rate"], y=simulated, mode="markers", marker=dict(color=AMBER, symbol="x", size=9), name="simulated"))
    fig.update_layout(xaxis_title="Share defective in the lot", yaxis_title="Chance the lot is accepted", xaxis_tickformat=".1%",
                      yaxis_tickformat=".0%", legend=dict(orientation="h", y=-0.2))
    show(fig, 420)
    st.caption("The operating-characteristic curve. The binomial model fits when the lot is much larger than the sample; for a "
               "sample that is a large part of a small lot the true curve is a little steeper.")
    with st.expander("The curve as a table"):
        st.dataframe(as_percent(curve, ["defect_rate", "p_accept"]), hide_index=True, column_config={
            "defect_rate": st.column_config.NumberColumn("Share defective", format="%.2f%%"),
            "p_accept": st.column_config.NumberColumn("Chance of acceptance", format="%.1f%%")})

# ============================================================ METHOD AND LIMITS
else:
    st.title("Method and limits")
    st.markdown(f"""
**Baseline.** Each supplier-part series gets a centre line from its lots before **{result.baseline_end:%Y-%m-%d}** and keeps it.
Later lots never move the limits, so a shift cannot hide by dragging the limits along. A series needs
{config.min_baseline_lots} baseline lots to be monitored.

**Charts.** p-chart: centre = defectives / units inspected in the baseline; for a lot of n units,
sigma = sqrt(centre x (1 - centre) / n) and the limits are centre -/+ 3 sigma. u-chart: the same with defects per unit and
sigma = sqrt(centre / n).

**Rules.** *Point beyond 3 sigma*; *2 of 3 beyond 2 sigma* on the same side; *8 in a row* on one side of the centre line.
*Count beyond the exact limit* replaces the first with the binomial (or Poisson) chance of a count this high at the
baseline rate, flagged below 0.00135: on small counts the 3-sigma limit is crossed by chance far more often than that.

**CUSUM and EWMA** add up the standardized rates (each lot's distance from the centre line in sigmas), so a shift too
small to cross a limit in one lot still shows after several.

**Alerts.** Flagged lots within {config.quiet_lots} lots of each other form one alert. The change date is the most likely single
step at or before the first flagged lot; the rates before and after carry 95% intervals.
""")
    st.subheader("Measured on the simulated data")
    st.caption("The simulated lots carry known injected shifts, so each method can be scored: how many it caught, how fast, and how "
               "often it raised an alarm on a series where nothing was injected. This table always uses the built-in simulated data, "
               "with the CUSUM and baseline settings from the sidebar.")
    measure_with = qm.MonitorConfig(baseline_end=str(base_end) if is_sample else None, cusum_k=cusum_k, cusum_h=cusum_h,
                                    min_baseline_lots=min_lots)
    table, by_size, by_count, info = measured(data_key(sample_data().lots), measure_with)
    events = info["events"]
    st.markdown(f"{info['series']} series, {info['monitored_series']} monitored; injected {events['jump']} jumps, {events['drift']} drifts "
                f"and {events['bad_lot']} single bad lots ({info['events_not_monitored']} on series that are not monitored), "
                f"{info['stable_series']} stable series.")
    shares = ["detected", "jump_detected", "drift_detected", "bad_lot_detected", "stable_series_with_alarm"]
    view = as_percent(table[["method"] + shares[:4] + ["median_lots_to_detect", "median_days_to_detect", "false_alarms_per_1000_lots",
                                                      "stable_series_with_alarm"]], shares)
    share = st.column_config.NumberColumn(format="%.0f%%")
    st.dataframe(view, hide_index=True, column_config={
        "detected": st.column_config.NumberColumn("Events detected", format="%.0f%%"), "jump_detected": share, "drift_detected": share,
        "bad_lot_detected": share, "median_lots_to_detect": st.column_config.NumberColumn("Median lots to detect", format="%.1f"),
        "median_days_to_detect": st.column_config.NumberColumn("Median days", format="%.0f"),
        "false_alarms_per_1000_lots": st.column_config.NumberColumn("False alarms per 1,000 stable lots", format="%.1f"),
        "stable_series_with_alarm": st.column_config.NumberColumn("Stable series with an alarm", format="%.0f%%")})
    fig = go.Figure(go.Scatter(x=table["stable_series_with_alarm"], y=table["detected"], mode="markers+text", text=table["method"],
                               textposition="top center", marker=dict(color=BLUE, size=11)))
    fig.update_layout(xaxis_title="Stable series with at least one false alarm", yaxis_title="Injected events detected",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    show(fig, 380)
    st.caption("The trade-off: up is better, left is better. No method is in the top-left corner.")
    left, right = st.columns(2)
    left.markdown("**Jumps by size, exact limit + CUSUM**")
    left.dataframe(as_percent(by_size, ["share_detected"]), hide_index=True, column_config={
        "factor": st.column_config.NumberColumn("Rate multiplied by", format="%.1f"), "share_detected": share})
    right.markdown("**Jumps and drifts by expected defectives per sample, exact limit + CUSUM**")
    right.dataframe(as_percent(by_count, ["share_detected"]), hide_index=True, column_config={"share_detected": share})

    st.subheader("Limits")
    st.markdown("""
- The sample data is simulated. Its counts are close to binomial; real inspection data is usually more variable from lot to lot,
  which means more false alarms than measured here.
- An alert says the counts are unlikely under the baseline rate. It does not say why, and some alerts are false alarms.
- Small samples make small shifts slow to detect: with less than one expected defective per sample, each lot says little.
- The baseline rate is an estimate from a few lots. If the baseline period was unusually good, later normal lots look bad,
  and the reverse. A shift that happened inside the baseline period is built into the limits and is not seen.
- The change date assumes one sudden step. For a slow drift it lands somewhere along the ramp.
- The sampling-plan calculator uses the binomial distribution and is not a substitute for any standard's tables.
- The cost of poor quality is an estimate from three unit costs you supply; escapes are inferred, not counted.
""")
