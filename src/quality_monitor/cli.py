"""Command line.

    quality-monitor sample --out data
    quality-monitor rates --data data --by supplier,month --out rates.csv
    quality-monitor alerts --data data --out alerts.csv
    quality-monitor chart --data data --supplier "Supplier 07" --part P-1023 --out chart.html
    quality-monitor pareto --data data --out pareto.csv
    quality-monitor scorecard --data data --out scorecard.csv
    quality-monitor plan --aql 0.01 --ltpd 0.06
    quality-monitor cost --data data --defective-unit 12 --rejected-lot 400 --escaped-unit 90
    quality-monitor report --data data --out report.html
    quality-monitor evaluate --data data --out detection.csv
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import __version__, evaluate
from .alerts import RULE_LABELS, RULES, MonitorConfig, alerts, monitor
from .data import SampleData, SchemaError, generate_sample_data, load_lots, load_truth, save_sample
from .rates import defect_pareto, rate_table
from .report import build_chart_page, build_report, headline, write_html
from .sampling import find_plan, oc_curve, plan_risks
from .scorecard import CostInputs, cost_of_poor_quality, supplier_scorecard

SAMPLE_SEED = 3
_PCT, _PCT1, _INT, _ONE = "{:.2%}".format, "{:.1%}".format, "{:,.0f}".format, "{:.1f}".format


def _show(df: pd.DataFrame, formatters: dict | None = None) -> None:
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_colwidth", 120):
        print(df.to_string(index=False, formatters={k: v for k, v in (formatters or {}).items() if k in df.columns}, na_rep=""))


def _config(args) -> MonitorConfig:
    """Monitor settings from the command line; anything not given keeps its default."""
    given = {}
    for name in ("kind", "baseline_end", "baseline_months", "min_baseline_lots", "direction", "cusum_k", "cusum_h", "ewma_lambda",
                 "ewma_width", "quiet_lots"):
        if getattr(args, name, None) is not None:
            given[name] = getattr(args, name)
    if getattr(args, "by", None):
        given["by"] = tuple(part.strip() for part in args.by.split(","))
    if getattr(args, "rules", None):
        given["rules"] = tuple(part.strip() for part in args.rules.split(","))
    return MonitorConfig(**given)


def _seeds(text: str) -> list[int]:
    """``1-20`` or ``3,5,8`` -> a list of seeds."""
    if "-" in text:
        low, high = text.split("-", 1)
        return list(range(int(low), int(high) + 1))
    return [int(part) for part in text.split(",")]


def _write(df: pd.DataFrame, path: str | None) -> None:
    if path:
        df.to_csv(path, index=False, date_format="%Y-%m-%d")
        print(f"\nWrote {path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="quality-monitor", description="Incoming quality monitoring: charts, alerts, scorecard, sampling plans.")
    p.add_argument("--version", action="version", version=f"quality-monitor {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sample", help="write simulated inspection lots (lots.csv) and what was injected (truth.csv) to a folder")
    s.add_argument("--out", default="data")
    s.add_argument("--seed", type=int, default=SAMPLE_SEED)

    def data(parser):
        parser.add_argument("--data", required=True, help="a CSV file of inspection lots, or a folder holding lots.csv")
        parser.add_argument("--as-of", help="ignore lots after this date (YYYY-MM-DD)")

    def settings(parser):
        parser.add_argument("--by", help="what makes a series: supplier,part (default), supplier, or part")
        parser.add_argument("--kind", choices=["p", "u"], help="p: share defective (default); u: defects per unit")
        parser.add_argument("--baseline-end", help="lots before this date set the limits (default: the first --baseline-months of the data)")
        parser.add_argument("--baseline-months", type=int)
        parser.add_argument("--min-baseline-lots", type=int)
        parser.add_argument("--rules", help=f"rules that raise an alert, comma-separated, from: {', '.join(RULES)}")
        parser.add_argument("--direction", choices=["up", "both"])
        parser.add_argument("--cusum-k", type=float)
        parser.add_argument("--cusum-h", type=float)
        parser.add_argument("--ewma-lambda", type=float)
        parser.add_argument("--ewma-width", type=float)
        parser.add_argument("--quiet-lots", type=int)

    def costs(parser, required: bool):
        parser.add_argument("--defective-unit", type=float, required=required, help="your cost per defective unit found at inspection")
        parser.add_argument("--rejected-lot", type=float, required=required, help="your cost per rejected lot")
        parser.add_argument("--escaped-unit", type=float, required=required, help="your cost per defective unit that gets past inspection")

    r = sub.add_parser("rates", help="defect rate, PPM and lot rejection rate by supplier, part and/or month")
    data(r)
    r.add_argument("--by", default="supplier", help="comma-separated: supplier, part, month")
    r.add_argument("--out")

    a = sub.add_parser("alerts", help="the alert list: which rule fired, when the change began, the rate before and after")
    data(a)
    settings(a)
    a.add_argument("--out", help="write every alert, open and closed, to this CSV file")

    c = sub.add_parser("chart", help="write the control chart of one series as an HTML page")
    data(c)
    settings(c)
    c.add_argument("--supplier")
    c.add_argument("--part")
    c.add_argument("--out", default="chart.html")
    c.add_argument("--note", default="", help="a line to print under the title, for example 'Simulated data'")

    pa = sub.add_parser("pareto", help="defectives by defect type, largest first")
    data(pa)
    pa.add_argument("--supplier")
    pa.add_argument("--part")
    pa.add_argument("--out")

    sc = sub.add_parser("scorecard", help="one row per supplier: PPM, lot rejection rate, open alerts, trend")
    data(sc)
    settings(sc)
    sc.add_argument("--out")

    pl = sub.add_parser("plan", help="single-sampling plan: find the smallest (n, c) for given risks, or check a plan you give")
    pl.add_argument("--aql", type=float, help="acceptable share defective, for example 0.01")
    pl.add_argument("--ltpd", type=float, help="share defective you want to keep out, for example 0.06")
    pl.add_argument("--producer-risk", type=float, default=0.05, help="largest chance of rejecting a lot at the AQL (default 0.05)")
    pl.add_argument("--consumer-risk", type=float, default=0.10, help="largest chance of accepting a lot at the LTPD (default 0.10)")
    pl.add_argument("--n", type=int, help="sample size of a plan to check")
    pl.add_argument("--c", type=int, help="acceptance number of a plan to check")
    pl.add_argument("--out", help="write the operating-characteristic curve to this CSV file")

    co = sub.add_parser("cost", help="an estimate of the cost of poor quality from your own unit costs")
    data(co)
    costs(co, required=True)
    co.add_argument("--by", default="supplier", choices=["supplier", "part"])
    co.add_argument("--out")

    rp = sub.add_parser("report", help="write the incoming quality report as an HTML page")
    data(rp)
    settings(rp)
    costs(rp, required=False)
    rp.add_argument("--out", default="report.html")
    rp.add_argument("--note", default="")

    e = sub.add_parser("evaluate", help="measure every method on simulated lots with known injected shifts")
    e.add_argument("--data", help="a folder written by 'sample' (lots.csv and truth.csv); without it, lots are simulated from --seed")
    e.add_argument("--seed", type=int, default=SAMPLE_SEED)
    e.add_argument("--seeds", help="also repeat on these seeds, for example 1-20")
    e.add_argument("--sources", action="store_true", help="also break the false alarms down by cause (slower)")
    settings(e)
    e.add_argument("--out", help="write the method comparison to this CSV file")
    e.add_argument("--events-out", help="write detection by method and kind of event to this CSV file")
    e.add_argument("--seeds-out", help="write the per-seed results to this CSV file")
    return p


def _plan(args) -> None:
    if (args.n is None) != (args.c is None):
        raise ValueError("give both --n and --c to check a plan")
    if args.n is None and (args.aql is None or args.ltpd is None):
        raise ValueError("give --aql and --ltpd to find a plan, or --n and --c to check one")
    if args.n is None:
        plan = find_plan(args.aql, args.ltpd, args.producer_risk, args.consumer_risk)
        print(f"Smallest plan meeting both risks: inspect n = {plan['n']} units, accept the lot if at most c = {plan['c']} are defective.")
    else:
        plan = plan_risks(args.n, args.c, args.aql, args.ltpd) if args.aql is not None and args.ltpd is not None else {"n": args.n, "c": args.c}
        print(f"Plan: inspect n = {args.n} units, accept the lot if at most c = {args.c} are defective.")
    if "producer_risk" in plan:
        print(f"A lot at {plan['aql']:.2%} defective is rejected with probability {plan['producer_risk']:.3f} (producer's risk).")
        print(f"A lot at {plan['ltpd']:.2%} defective is accepted with probability {plan['consumer_risk']:.3f} (consumer's risk).")
    curve = oc_curve(plan["n"], plan["c"])
    print("\nChance of acceptance by share defective (binomial; computed, not taken from any standard's tables):")
    _show(curve.iloc[::6], {"defect_rate": _PCT, "p_accept": "{:.3f}".format})
    _write(curve, args.out)


def _evaluate(args) -> None:
    config = _config(args)
    sample = SampleData(load_lots(args.data), load_truth(args.data)) if args.data else generate_sample_data(seed=args.seed)
    info = evaluate.summary(sample, config)
    events = info["events"]
    print(f"{info['lots']:,} simulated lots, {info['suppliers']} suppliers, {info['series']} supplier-part series "
          f"({info['monitored_series']} monitored; limits from lots before {info['baseline_end']:%Y-%m-%d}).")
    print(f"Injected: {events['jump']} jumps, {events['drift']} drifts, {events['bad_lot']} single bad lots "
          f"({info['events_not_monitored']} on series that are not monitored); {info['stable_series']} stable series. "
          f"Median sample {info['median_sample_size']:.0f} units, overall {info['overall_defect_rate']:.2%} defective.\n")
    outcomes = evaluate.series_outcomes(sample, config)
    table = evaluate.detection_performance(outcomes=outcomes)
    shown = table[["method", "detected", "jump_detected", "drift_detected", "bad_lot_detected", "median_lots_to_detect",
                   "median_days_to_detect", "false_alarms_per_1000_lots", "stable_series_with_alarm"]]
    _show(shown, {c: _PCT1 for c in ("detected", "jump_detected", "drift_detected", "bad_lot_detected", "stable_series_with_alarm")}
          | {"median_lots_to_detect": _ONE, "median_days_to_detect": _ONE, "false_alarms_per_1000_lots": _ONE})
    print("\nJumps by size, default rules:")
    _show(evaluate.detection_by_size(outcomes), {"share_detected": _PCT1, "median_lots_to_detect": _ONE})
    print("\nJumps and drifts by expected defectives per sample at the baseline rate, default rules:")
    _show(evaluate.detection_by_expected_count(outcomes), {"share_detected": _PCT1, "median_lots_to_detect": _ONE})
    for kind in ("jump", "drift"):
        cp = evaluate.change_point_accuracy(sample, config, kind)
        print(f"\nChange-point estimate, {cp['events']} detected {kind}s: median error {cp['median_error_lots']:.0f} lot(s) "
              f"({cp['median_error_days']:.0f} days); {cp['within_two_lots']:.0%} within two lots of the true start.", end="")
    real = evaluate.alert_precision(sample, config)
    print(f"\n\nAlert list with the rules in use: {real['alerts']} alerts, {real['matching_an_event']} raised while an injected event was "
          f"in effect and {real['false_alarms']} false; of {real['open_alerts']} still open, {real['open_matching']} match an event.", end="")
    check = evaluate.oc_check(80, 2)
    print(f"\n\nOC curve of plan n=80, c=2 against a simulation of 20,000 lots per point: largest gap "
          f"{check['difference'].abs().max():.4f} in probability.")
    _write(table, args.out)
    _write(evaluate.detection_by_event(outcomes=outcomes), args.events_out)
    if args.seeds:
        seeds = _seeds(args.seeds)
        pooled = evaluate.pooled_outcomes(seeds, config)
        runs = evaluate.seed_check(outcomes=pooled)
        print(f"\nRepeated on {len(seeds)} simulated data sets (seeds {args.seeds}): average, lowest and highest.")
        short = evaluate.seed_summary(runs)
        _show(short[["method", "detected_mean", "detected_min", "detected_max", "median_lots_to_detect_mean",
                     "false_alarms_per_1000_lots_mean", "false_alarms_per_1000_lots_min", "false_alarms_per_1000_lots_max",
                     "stable_series_with_alarm_mean"]],
              {c: _PCT1 for c in ("detected_mean", "detected_min", "detected_max", "stable_series_with_alarm_mean")}
              | {c: _ONE for c in ("median_lots_to_detect_mean", "false_alarms_per_1000_lots_mean", "false_alarms_per_1000_lots_min",
                                   "false_alarms_per_1000_lots_max")})
        print("\nPooled over those data sets, default rules. Jumps by size:")
        _show(evaluate.detection_by_size(pooled), {"share_detected": _PCT1, "median_lots_to_detect": _ONE})
        print("\nJumps and drifts by expected defectives per sample at the baseline rate:")
        _show(evaluate.detection_by_expected_count(pooled), {"share_detected": _PCT1, "median_lots_to_detect": _ONE})
        _write(runs, args.seeds_out)
    if args.sources:
        sources = evaluate.false_alarm_sources(config=config)
        print("\nFalse alarms per 1,000 stable lots by cause (seeds 1 to 5):")
        _show(sources.pivot(index="method", columns="scenario", values="false_alarms_per_1000_lots")
              .reindex(list(evaluate.METHODS))[list(dict.fromkeys(sources["scenario"]))].round(1).reset_index())


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "sample":
            sample = generate_sample_data(seed=args.seed)
            save_sample(sample, args.out)
            print(f"Wrote {len(sample.lots):,} simulated inspection lots for {sample.lots['supplier'].nunique()} suppliers and "
                  f"{len(sample.truth)} supplier-part series to {args.out} (lots.csv, truth.csv). Not real data.")
            return 0
        if args.command == "plan":
            _plan(args)
            return 0
        if args.command == "evaluate":
            _evaluate(args)
            return 0
        lots = load_lots(args.data)
        if args.as_of:
            lots = lots[lots["date"] <= pd.Timestamp(args.as_of)].reset_index(drop=True)
            if lots.empty:
                raise ValueError(f"no lots on or before {args.as_of}")
        if args.command == "rates":
            table = rate_table(lots, [part.strip() for part in args.by.split(",") if part.strip()])
            _show(table.head(25), {"defect_rate": _PCT, "ppm": _INT, "defects_per_unit": "{:.4f}".format, "rejection_rate": _PCT1,
                                   "inspected": _INT, "month": "{:%Y-%m}".format})
            if len(table) > 25:
                print(f"... {len(table) - 25} more row(s)")
            _write(table, args.out)
        elif args.command == "pareto":
            table = defect_pareto(lots, args.supplier, args.part)
            _show(table, {"share": _PCT1, "cumulative_share": _PCT1})
            _write(table, args.out)
        elif args.command == "cost":
            table = cost_of_poor_quality(lots, CostInputs(args.defective_unit, args.rejected_lot, args.escaped_unit), args.by)
            print(f"Estimated cost of poor quality: {table['total_cost'].sum():,.0f} in the currency of your unit costs. "
                  "An estimate: escapes are inferred, not counted.\n")
            _show(table.head(15), {c: _INT for c in table.columns if c != args.by})
            _write(table, args.out)
        elif args.command == "chart":
            config = _config(args)
            print(f"Wrote {write_html(build_chart_page(lots, args.supplier, args.part, config, note=args.note), args.out)}")
        elif args.command == "report":
            config = _config(args)
            given = [args.defective_unit, args.rejected_lot, args.escaped_unit]
            if any(v is not None for v in given) and any(v is None for v in given):
                raise ValueError("give all three unit costs (--defective-unit, --rejected-lot, --escaped-unit) or none")
            unit_costs = CostInputs(*given) if given[0] is not None else None
            print(f"Wrote {write_html(build_report(lots, config, unit_costs, note=args.note), args.out)}")
        else:
            config = _config(args)
            result = monitor(lots, config)
            found = alerts(result)
            if args.command == "alerts":
                print(headline(lots, result, found))
                print(f"Limits from lots before {result.baseline_end:%Y-%m-%d}. Rules: {', '.join(RULE_LABELS[r] for r in config.rules)}.\n")
                by = list(config.by)
                view = found[found["status"] == "open"][by + ["pattern", "first_signal", "rules", "change_date", "rate_before", "rate_after",
                                                              "after_low", "after_high"]]
                rate = _PCT if config.kind == "p" else "{:.4f}".format
                _show(view.head(25), {"first_signal": "{:%Y-%m-%d}".format, "change_date": "{:%Y-%m-%d}".format, "rate_before": rate,
                                      "rate_after": rate, "after_low": rate, "after_high": rate})
                if len(view) > 25:
                    print(f"... {len(view) - 25} more open alert(s)")
                _write(found, args.out)
            else:
                card = supplier_scorecard(lots, result=result)
                _show(card.head(20).drop(columns=["trend_z", "defectives", "rejected_lots"]),
                      {"ppm": _INT, "ppm_recent": _INT, "ppm_prior": _INT, "inspected": _INT, "lot_rejection_rate": _PCT1})
                if len(card) > 20:
                    print(f"... {len(card) - 20} more supplier(s)")
                _write(card, args.out)
    except (SchemaError, ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
