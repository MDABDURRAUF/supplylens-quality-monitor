"""SupplyLens Quality Monitor: incoming quality monitoring from inspection lots."""

__version__ = "0.1.0"

from . import evaluate  # noqa: E402
from .alerts import (DEFAULT_RULES, RULE_LABELS, RULES, MonitorConfig, MonitorResult, alerts, baseline_end,  # noqa: E402
                     chart_series, estimate_change_point, monitor)
from .charts import p_chart, tail_probability, u_chart  # noqa: E402
from .data import (SampleData, SchemaError, generate_sample_data, load_lots, load_truth, save_sample,  # noqa: E402
                   validate_lots)
from .rates import defect_pareto, ppm, rate_table, summarise  # noqa: E402
from .report import build_chart_page, build_report, control_chart_svg, headline, write_html  # noqa: E402
from .rules import beyond_limit, run_same_side, two_of_three  # noqa: E402
from .sampling import accept_probability, find_plan, oc_curve, plan_risks, simulate_acceptance  # noqa: E402
from .scorecard import CostInputs, cost_of_poor_quality, supplier_scorecard, trend_z  # noqa: E402
from .sequential import cusum, ewma  # noqa: E402
from .stats import binom_cdf, binom_pmf, binom_sf, poisson_cdf, poisson_sf, wilson_interval  # noqa: E402

__all__ = [
    "CostInputs", "DEFAULT_RULES", "MonitorConfig", "MonitorResult", "RULES", "RULE_LABELS", "SampleData", "SchemaError",
    "accept_probability", "alerts", "baseline_end", "beyond_limit", "binom_cdf", "binom_pmf", "binom_sf", "build_chart_page",
    "build_report", "chart_series", "control_chart_svg", "cost_of_poor_quality", "cusum", "defect_pareto", "estimate_change_point",
    "evaluate", "ewma", "find_plan", "generate_sample_data", "headline", "load_lots", "load_truth", "monitor", "oc_curve", "p_chart",
    "plan_risks", "poisson_cdf", "poisson_sf", "ppm", "rate_table", "run_same_side", "save_sample", "simulate_acceptance",
    "summarise", "supplier_scorecard", "tail_probability", "trend_z", "two_of_three", "u_chart", "validate_lots", "wilson_interval",
    "write_html",
]
