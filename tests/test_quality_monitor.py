import math

import numpy as np
import pandas as pd
import pytest

import quality_monitor as qm
from quality_monitor import evaluate
from quality_monitor.cli import main

DEFAULT = "Exact limit + CUSUM (default)"


def make_lots(defectives, sample_size=100, start="2025-01-01", every=7, supplier="Supplier A", part="P-1", lot_size=1000, **extra):
    """A hand-built series: one lot every ``every`` days."""
    n = len(defectives)
    frame = pd.DataFrame({"date": pd.Timestamp(start) + pd.to_timedelta(np.arange(n) * every, unit="D"), "supplier": supplier,
                          "part": part, "lot_size": lot_size, "sample_size": sample_size, "defectives": defectives, **extra})
    return qm.validate_lots(frame)


@pytest.fixture(scope="module")
def sample():
    return qm.generate_sample_data()


@pytest.fixture(scope="module")
def outcomes(sample):
    return evaluate.series_outcomes(sample)


@pytest.fixture(scope="module")
def small():
    return qm.generate_sample_data(seed=3, suppliers=8)


# ------------------------------------------------------------------ input
def test_validation_names_every_problem():
    good = pd.DataFrame({"date": ["2025-01-06", "2025-01-02"], "supplier": ["S1", "S1"], "part": ["P1", "P1"], "lot_size": [500, 500],
                         "sample_size": [50, 50], "defectives": [1, 0], "disposition": ["Rejected", "ok"]})
    clean = qm.validate_lots(good)
    assert list(clean["date"]) == [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-06")]  # sorted by date
    assert list(clean["disposition"]) == ["accept", "reject"]
    assert list(clean["defects"]) == [0, 1] and list(clean["defect_type"]) == ["", ""]  # optional columns filled in

    with pytest.raises(qm.SchemaError, match="missing column.*sample_size"):
        qm.validate_lots(good.drop(columns="sample_size"))
    bad = good.copy()
    bad["date"] = ["not a date", "2025-01-02"]
    bad["defectives"] = [60, 0]
    bad["disposition"] = ["maybe", "ok"]
    with pytest.raises(qm.SchemaError) as error:
        qm.validate_lots(bad)
    message = str(error.value)
    assert "1 row(s) have a 'date' that could not be read" in message
    assert "more 'defectives' than units inspected" in message and "neither accept nor reject" in message
    with pytest.raises(qm.SchemaError, match="not a whole number"):
        qm.validate_lots(good.assign(defectives=[0.5, 1]))
    with pytest.raises(qm.SchemaError, match="larger than the 'lot_size'"):
        qm.validate_lots(good.assign(sample_size=[600, 50]))


def test_ppm_and_rejection_rate_by_hand():
    lots = qm.validate_lots(pd.DataFrame({
        "date": ["2025-01-05", "2025-01-20", "2025-02-03", "2025-02-10"], "supplier": ["A", "A", "A", "B"], "part": ["P1", "P1", "P2", "P1"],
        "lot_size": [1000, 1000, 500, 800], "sample_size": [100, 150, 50, 200], "defectives": [1, 2, 3, 0],
        "defects": [1, 4, 3, 0], "disposition": ["accept", "accept", "reject", "accept"]}))
    by_supplier = qm.rate_table(lots, "supplier").set_index("supplier")
    # Supplier A: 6 defectives in 300 inspected = 2.0% = 20,000 PPM; one of three lots rejected.
    assert by_supplier.loc["A", "inspected"] == 300 and by_supplier.loc["A", "defectives"] == 6
    assert by_supplier.loc["A", "defect_rate"] == pytest.approx(0.02)
    assert by_supplier.loc["A", "ppm"] == pytest.approx(20000.0)
    assert by_supplier.loc["A", "defects_per_unit"] == pytest.approx(8 / 300)
    assert by_supplier.loc["A", "rejection_rate"] == pytest.approx(1 / 3)
    assert by_supplier.loc["B", "ppm"] == 0.0 and by_supplier.loc["B", "rejection_rate"] == 0.0
    assert qm.ppm(3, 1500) == pytest.approx(2000.0) and math.isnan(qm.ppm(0, 0))

    monthly = qm.rate_table(lots, ["supplier", "month"])
    january = monthly[(monthly["supplier"] == "A") & (monthly["month"] == pd.Timestamp("2025-01-01"))].iloc[0]
    assert january["lots"] == 2 and january["ppm"] == pytest.approx(3 / 250 * 1e6)  # 12,000 PPM
    overall = qm.summarise(lots)
    assert overall["ppm"] == pytest.approx(6 / 500 * 1e6) and overall["rejection_rate"] == pytest.approx(0.25)
    # Without a disposition column the rejection rate is unknown, not zero.
    assert math.isnan(qm.summarise(qm.validate_lots(lots.drop(columns="disposition")))["rejection_rate"])


def test_defect_pareto_by_hand():
    lots = make_lots([4, 0, 3, 2, 1], defect_type=["burr", "", "crack", "burr", None])
    pareto = qm.defect_pareto(lots)
    assert list(pareto["defect_type"]) == ["burr", "crack", "(not recorded)"]
    assert list(pareto["defectives"]) == [6, 3, 1] and list(pareto["lots"]) == [2, 1, 1]
    assert list(pareto["share"]) == pytest.approx([0.6, 0.3, 0.1])
    assert list(pareto["cumulative_share"]) == pytest.approx([0.6, 0.9, 1.0])
    assert qm.defect_pareto(lots, supplier="nobody").empty


# ----------------------------------------------------------------- charts
def test_p_chart_limits_by_hand():
    # Baseline: the first four lots, 10 defectives in 450 units -> centre 0.022222.
    chart = qm.p_chart([2, 4, 3, 1, 10], [100, 200, 100, 50, 100], baseline=[True, True, True, True, False])
    assert chart["center"].iloc[0] == pytest.approx(0.0222222, abs=1e-7)
    # n = 100: sigma = sqrt(0.022222 * 0.977778 / 100) = 0.014740; UCL = 0.022222 + 3 * 0.014740 = 0.066443
    assert chart["sigma"].iloc[0] == pytest.approx(0.014740, abs=1e-6)
    assert chart["ucl"].iloc[0] == pytest.approx(0.066443, abs=1e-6)
    # n = 200: sigma = 0.010423, UCL = 0.053491;  n = 50: sigma = 0.020846, UCL = 0.084761
    assert chart["ucl"].iloc[1] == pytest.approx(0.053491, abs=1e-6)
    assert chart["ucl"].iloc[3] == pytest.approx(0.084761, abs=1e-6)
    assert (chart["lcl"] == 0).all()  # 0.022222 - 3 sigma is below zero for every sample size here
    # The last lot: 10 / 100 = 0.10, (0.10 - 0.022222) / 0.014740 = 5.2766 sigmas out.
    assert chart["rate"].iloc[4] == pytest.approx(0.10) and chart["z"].iloc[4] == pytest.approx(5.2766, abs=1e-3)
    # A lower limit above zero: centre 0.2, n = 400 -> sigma 0.02, limits 0.14 and 0.26.
    wide = qm.p_chart([80, 80], [400, 400])
    assert wide["lcl"].iloc[0] == pytest.approx(0.14) and wide["ucl"].iloc[0] == pytest.approx(0.26)
    with pytest.raises(ValueError):
        qm.p_chart([5], [4])


def test_u_chart_limits_by_hand():
    # 100 defects in 200 units -> centre 0.5 defects per unit.
    chart = qm.u_chart([25, 50, 25], [50, 100, 50])
    assert chart["center"].iloc[0] == pytest.approx(0.5)
    # n = 50: sigma = sqrt(0.5 / 50) = 0.1 -> limits 0.2 and 0.8;  n = 100: sigma = 0.070711 -> 0.287868 and 0.712132
    assert chart["lcl"].iloc[0] == pytest.approx(0.2) and chart["ucl"].iloc[0] == pytest.approx(0.8)
    assert chart["lcl"].iloc[1] == pytest.approx(0.287868, abs=1e-6) and chart["ucl"].iloc[1] == pytest.approx(0.712132, abs=1e-6)
    # More defects than units is fine on a u-chart: 90 defects on 50 units = 1.8 per unit, 13 sigmas out.
    high = qm.u_chart([25, 50, 25, 90], [50, 100, 50, 50], baseline=[True, True, True, False])
    assert high["rate"].iloc[3] == pytest.approx(1.8) and high["z"].iloc[3] == pytest.approx(13.0)


def test_limits_come_only_from_the_baseline():
    rng = np.random.default_rng(0)
    lots = make_lots(rng.binomial(200, 0.02, 40), sample_size=200)  # weekly lots from 2025-01-01; the baseline ends 2025-07-01
    config = qm.MonitorConfig()
    before = qm.monitor(lots, config).points
    n_base = int(before["baseline"].sum())
    assert n_base == 26 and (before["date"][before["baseline"]] < pd.Timestamp("2025-07-01")).all()
    assert before["center"].iloc[0] == pytest.approx(lots["defectives"].iloc[:26].sum() / (26 * 200))

    # Make every lot after the baseline terrible: the centre line and every limit stay where they were.
    changed = lots.copy()
    changed.loc[changed.index >= n_base, ["defectives", "defects"]] = 150
    after = qm.monitor(qm.validate_lots(changed), config).points
    for column in ("center", "sigma", "lcl", "ucl"):
        assert np.array_equal(before[column].to_numpy(), after[column].to_numpy())
    assert after["signal"].iloc[n_base:].all() and not after["signal"].iloc[:n_base].any()  # the rules never run on baseline lots

    # What is flagged up to a date does not depend on lots after it.
    cut = lots["date"].iloc[32]
    early = qm.monitor(qm.validate_lots(changed), config, as_of=cut).points
    for column in list(qm.RULES) + ["z", "cusum_value", "ewma_value"]:
        assert np.array_equal(early[column].to_numpy(), after[column].to_numpy()[:len(early)], equal_nan=True)


def test_short_or_empty_baselines():
    lots = pd.concat([make_lots([1] * 30, part="weekly"), make_lots([1] * 9, part="monthly", every=30),
                      make_lots([0] * 26 + [0, 1, 0, 1], part="clean")], ignore_index=True)
    result = qm.monitor(qm.validate_lots(lots))
    series = result.series.set_index("part")
    assert bool(series.loc["weekly", "monitored"]) and not series.loc["monthly", "monitored"]
    assert "only 7 lot(s) in the baseline period; 8 are needed" in series.loc["monthly", "reason"]
    assert set(result.points["part"]) == {"weekly", "clean"}
    # No defectives in the baseline: the centre line is half a defective over the 2,600 baseline units, not zero,
    # so one defective in a later lot of 100 is not an alarm.
    clean = result.chart("Supplier A", "clean")
    assert clean["center"].iloc[0] == pytest.approx(0.5 / 2600) and clean["center_floored"].all()
    assert not clean["exact_limit"].any()
    assert qm.monitor(qm.validate_lots(lots), qm.MonitorConfig(min_baseline_lots=5)).series["monitored"].all()


# ------------------------------------------------------------------ rules
def test_rule_one_point_beyond_three_sigma():
    z = [0.0, 2.9, 3.0, 3.1, -3.5, 1.0]
    assert list(qm.beyond_limit(z)) == [False, False, False, True, False, False]  # exactly 3 is not beyond
    assert list(qm.beyond_limit(z, side="lower")) == [False, False, False, False, True, False]
    assert list(qm.beyond_limit(z, side="both")) == [False, False, False, True, True, False]


def test_rule_two_of_three_beyond_two_sigma():
    #    0    1    2    3    4    5    6     7     8
    z = [2.5, 0.0, 2.1, 0.0, 0.0, 2.2, 2.3, -2.5, -2.4]
    # lot 2 completes "two of three" with lot 0; lot 5 stands alone; lot 6 follows lot 5.
    assert list(qm.two_of_three(z)) == [False, False, True, False, False, False, True, False, False]
    assert list(qm.two_of_three(z, side="lower")) == [False] * 8 + [True]
    # Opposite sides do not combine: one high and one low point is not a signal.
    assert not qm.two_of_three([2.5, -2.5, 0.0], side="both").any()


def test_rule_eight_in_a_row_on_one_side():
    z = [0.5] * 7 + [-0.1] + [0.2] * 8 + [0.3]
    flags = qm.run_same_side(z)
    assert not flags[:15].any()  # seven in a row, a break, then the eighth of the new run is lot 15
    assert flags[15] and flags[16]
    assert not qm.run_same_side([0.5] * 4 + [0.0] + [0.5] * 4).any()  # a point on the centre line breaks the run
    assert list(qm.run_same_side([-1.0] * 8, side="lower")) == [False] * 7 + [True]
    assert list(qm.run_same_side([1.0, 1.0, 1.0], length=3)) == [False, False, True]


# ------------------------------------------------------- CUSUM and EWMA
def test_cusum_recursion_by_hand():
    out = qm.cusum([0.5, 1.5, 2.0, -1.0, 3.0], k=0.5, h=3.0)
    # upper: max(0, 0 + 0.5 - 0.5) = 0;  0 + 1.5 - 0.5 = 1;  1 + 2 - 0.5 = 2.5;  2.5 - 1 - 0.5 = 1;  1 + 3 - 0.5 = 3.5
    assert list(out["upper"]) == pytest.approx([0.0, 1.0, 2.5, 1.0, 3.5])
    # lower: only the fourth lot is below the centre: 0 + 1 - 0.5 = 0.5, then back to zero
    assert list(out["lower"]) == pytest.approx([0.0, 0.0, 0.0, 0.5, 0.0])
    assert list(out["signal_upper"]) == [False, False, False, False, True] and not out["signal_lower"].any()
    # With a ceiling of 6 the sum stops climbing and clears sooner once the rate is back: 3.5, 6 (not 7), 6, 4.5, 3.0.
    capped = qm.cusum([4.0, 4.0, 4.0, -1.0, -1.0], k=0.5, h=3.0, cap=6.0)
    assert list(capped["upper"]) == pytest.approx([3.5, 6.0, 6.0, 4.5, 3.0])
    assert list(capped["signal_upper"]) == [True, True, True, True, False]
    assert list(qm.cusum([4.0, 4.0, 4.0, -1.0, -1.0], k=0.5, h=3.0)["upper"]) == pytest.approx([3.5, 7.0, 10.5, 9.0, 7.5])


def test_ewma_recursion_by_hand():
    out = qm.ewma([1.0, 2.0, 0.0], lam=0.2, width=3.0)
    # 0.2 * 1 = 0.2;  0.2 * 2 + 0.8 * 0.2 = 0.56;  0.8 * 0.56 = 0.448
    assert list(out["ewma"]) == pytest.approx([0.2, 0.56, 0.448])
    # sigma after 1 lot: sqrt(0.2 / 1.8 * (1 - 0.8^2)) = 0.2;  after 2: sqrt(0.2 / 1.8 * (1 - 0.8^4)) = 0.256125
    assert out["sigma"].iloc[0] == pytest.approx(0.2) and out["sigma"].iloc[1] == pytest.approx(0.256125, abs=1e-6)
    assert out["ucl"].iloc[0] == pytest.approx(0.6) and not out["signal_upper"].any()
    # A steady two-sigma shift: 0.4, 0.72, 0.976 against limits 0.6, 0.768, 0.859, so the third lot signals.
    shifted = qm.ewma([2.0] * 6, lam=0.2, width=3.0)
    assert shifted["ewma"].iloc[2] == pytest.approx(0.976) and shifted["ucl"].iloc[2] == pytest.approx(0.859, abs=1e-3)
    assert list(shifted["signal_upper"]) == [False, False, True, True, True, True]
    assert list(qm.ewma([-2.0] * 3, lam=0.2, width=3.0)["signal_lower"]) == [False, False, True]


# ------------------------------------------------------------ alerts
def test_change_point_on_a_clean_step():
    count, size = [1] * 10 + [5] * 6, [100] * 16
    found = qm.estimate_change_point(count, size)
    assert found["index"] == 10 and found["rate_before"] == pytest.approx(0.01) and found["rate_after"] == pytest.approx(0.05)
    assert found["gain"] > 5
    # Restricting the search moves the estimate to the nearest allowed lot.
    assert qm.estimate_change_point(count, size, last=8)["index"] == 8
    # No change: nothing much to gain from any split.
    assert qm.estimate_change_point([2] * 16, size)["gain"] == pytest.approx(0.0, abs=1e-9)
    # Works on defects per unit too.
    assert qm.estimate_change_point([10] * 5 + [40] * 5, [50] * 10, kind="u")["index"] == 5


def test_obvious_shift_raises_an_open_alert_with_the_right_story():
    # 26 baseline lots at 2 in 200 (1%), four more the same, then 9 in 200 (4.5%) from lot 30 on.
    lots = make_lots([2] * 30 + [9] * 6, sample_size=200)
    result = qm.monitor(lots)
    chart = result.chart("Supplier A", "P-1")
    assert not chart["signal"].iloc[:30].any()
    assert chart["exact_limit"].iloc[30]  # P(9 or more of 200 at 1%) is about 0.0002
    found = qm.alerts(result)
    assert len(found) == 1
    alert = found.iloc[0]
    assert alert["status"] == "open" and alert["pattern"] == "sustained" and alert["signal_lots"] == 6
    assert alert["first_signal"] == lots["date"].iloc[30] and alert["change_date"] == lots["date"].iloc[30]
    assert "CUSUM" in alert["rules"] and "exact limit" in alert["rules"]
    # Before: 60 defectives in 6,000 units; after: 54 in 1,200.
    assert alert["rate_before"] == pytest.approx(0.01) and alert["rate_after"] == pytest.approx(0.045)
    assert (alert["after_low"], alert["after_high"]) == pytest.approx(qm.wilson_interval(54, 1200))
    assert alert["after_low"] > alert["before_high"] and alert["ratio"] == pytest.approx(4.5)
    assert alert["lots_since_change"] == 6 and "4.50% after" in alert["sentence"]


def test_single_bad_lot_closes_and_two_alerts_stay_separate():
    # One bad lot (lot 28), then quiet; much later a second, lasting change from lot 40.
    lots = make_lots([2] * 28 + [12] + [2] * 11 + [10] * 4, sample_size=200)
    found = qm.alerts(lots).sort_values("first_signal").reset_index(drop=True)
    assert list(found["pattern"]) == ["single lot", "sustained"] and list(found["status"]) == ["closed", "open"]
    assert found.loc[0, "first_signal"] == found.loc[0, "last_signal"] == lots["date"].iloc[28]
    assert found.loc[0, "change_date"] == lots["date"].iloc[28] and found.loc[0, "rate_after"] == pytest.approx(0.06)
    assert found.loc[1, "change_date"] == lots["date"].iloc[40]
    # The second alert's "before" starts after the first alert ended: 11 lots at 2 in 200.
    assert found.loc[1, "rate_before"] == pytest.approx(0.01)
    assert len(qm.alerts(lots, status="open")) == 1
    # As of a date before the second change, only the closed alert exists.
    assert list(qm.alerts(lots, as_of=lots["date"].iloc[38])["status"]) == ["closed"]


def test_in_control_series_raise_few_alarms():
    rng = np.random.default_rng(42)
    frames = [make_lots(rng.binomial(200, 0.02, 60), sample_size=200, part=f"P-{i}") for i in range(150)]
    result = qm.monitor(qm.validate_lots(pd.concat(frames, ignore_index=True)))
    live = result.points[~result.points["baseline"]]
    assert len(live) == 150 * 34
    per_series = live.groupby("part")["signal"].any()
    assert per_series.mean() < 0.12            # default rules: few series with any alarm over 34 lots
    assert live["exact_limit"].mean() < 0.004  # the exact limit stays near its nominal 1.35 per 1,000
    assert live["exact_limit"].sum() <= live["beyond_3_sigma"].sum()


def test_u_chart_monitoring_and_two_sided_rules():
    rise = make_lots([2] * 30 + [9] * 6, sample_size=200, defects=[3] * 30 + [14] * 6)
    result = qm.monitor(rise, qm.MonitorConfig(kind="u"))
    chart = result.chart("Supplier A", "P-1")
    assert chart["center"].iloc[0] == pytest.approx(3 / 200) and chart["rate"].iloc[-1] == pytest.approx(14 / 200)
    assert chart["signal"].iloc[30:].all() and not chart["signal"].iloc[:30].any()
    alert = qm.alerts(result).iloc[0]
    assert alert["rate_after"] == pytest.approx(14 / 200) and "defects per unit" in alert["sentence"]

    fall = make_lots([20] * 30 + [2] * 10, sample_size=200)
    assert not qm.monitor(fall).points["signal"].any()  # by default only a rise is flagged
    both = qm.monitor(fall, qm.MonitorConfig(direction="both", rules=("beyond_3_sigma", "cusum"))).points
    assert both["signal"].iloc[30:].any() and both["beyond_3_sigma"].iloc[30]
    with pytest.raises(ValueError):
        qm.MonitorConfig(rules=("no_such_rule",))


# ------------------------------------------------------ sampling plans
def test_binomial_and_poisson_probabilities_by_hand():
    # n = 5, p = 0.2: 0.8^5 = 0.32768, 5 * 0.2 * 0.8^4 = 0.4096, 10 * 0.04 * 0.512 = 0.2048, ...
    assert list(qm.binom_pmf(5, 0.2)) == pytest.approx([0.32768, 0.4096, 0.2048, 0.0512, 0.0064, 0.00032])
    assert qm.binom_cdf(1, 5, 0.2) == pytest.approx(0.73728) and qm.binom_sf(2, 5, 0.2) == pytest.approx(0.26272)
    assert qm.binom_cdf(-1, 5, 0.2) == 0.0 and qm.binom_cdf(5, 5, 0.2) == 1.0 and qm.binom_sf(0, 5, 0.2) == 1.0
    assert qm.binom_pmf(2000, 0.01).sum() == pytest.approx(1.0)  # no overflow for a large sample
    assert list(qm.binom_pmf(3, 0.0)) == [1, 0, 0, 0] and list(qm.binom_pmf(3, 1.0)) == [0, 0, 0, 1]
    # Poisson, mean 1.5: e^-1.5 * (1 + 1.5 + 1.125) = 0.808847
    assert qm.poisson_cdf(2, 1.5) == pytest.approx(0.808847, abs=1e-6) and qm.poisson_sf(3, 1.5) == pytest.approx(0.191153, abs=1e-6)
    # Wilson interval for 2 defectives in 100, by hand: 0.00550 to 0.07001
    low, high = qm.wilson_interval(2, 100)
    assert low == pytest.approx(0.00550, abs=1e-5) and high == pytest.approx(0.07001, abs=1e-5)


def test_oc_curve_and_risks_by_hand():
    # n = 10, c = 1 at 10% defective: 0.9^10 + 10 * 0.1 * 0.9^9 = 0.348678 + 0.387420 = 0.736099
    assert qm.accept_probability(10, 1, 0.10) == pytest.approx(0.736099, abs=1e-6)
    # c = 0: acceptance is (1 - p)^n
    assert qm.accept_probability(20, 0, 0.05) == pytest.approx(0.95 ** 20)
    risks = qm.plan_risks(10, 1, aql=0.02, ltpd=0.30)
    # at 2%: 0.98^10 + 10 * 0.02 * 0.98^9 = 0.983822 -> producer's risk 0.016178
    assert risks["producer_risk"] == pytest.approx(0.016178, abs=1e-6)
    # at 30%: 0.7^10 + 10 * 0.3 * 0.7^9 = 0.149308 -> consumer's risk
    assert risks["consumer_risk"] == pytest.approx(0.149308, abs=1e-6)
    curve = qm.oc_curve(10, 1)
    assert curve["p_accept"].iloc[0] == 1.0 and curve["p_accept"].is_monotonic_decreasing and curve["p_accept"].iloc[-1] < 0.01
    assert list(qm.oc_curve(10, 1, rates=[0.1])["p_accept"]) == pytest.approx([0.736099], abs=1e-6)
    with pytest.raises(ValueError):
        qm.plan_risks(10, 1, aql=0.05, ltpd=0.02)


def test_plan_search_meets_its_risks_and_is_the_smallest():
    plan = qm.find_plan(aql=0.01, ltpd=0.06, producer_risk=0.05, consumer_risk=0.10)
    assert plan["producer_risk"] <= 0.05 and plan["consumer_risk"] <= 0.10
    assert plan["producer_risk"] == pytest.approx(1 - qm.accept_probability(plan["n"], plan["c"], 0.01))
    # Brute force: no smaller sample, with any acceptance number, meets both risks.
    for n in range(1, plan["n"]):
        for c in range(0, min(n, 12) + 1):
            assert not (1 - qm.binom_cdf(c, n, 0.01) <= 0.05 and qm.binom_cdf(c, n, 0.06) <= 0.10), (n, c)
    # Zero acceptance number when only the consumer's risk binds: smallest n with 0.9^n <= 0.10 is 22.
    loose = qm.find_plan(aql=0.0001, ltpd=0.10, producer_risk=0.05, consumer_risk=0.10)
    assert (loose["n"], loose["c"]) == (22, 0)
    with pytest.raises(ValueError, match="too close"):
        qm.find_plan(aql=0.0500, ltpd=0.0501, max_n=2000)


def test_oc_curve_matches_a_direct_simulation():
    check = evaluate.oc_check(80, 2, lots=20000, seed=1)
    assert len(check) == 8 and (check["difference"].abs() < 0.015).all()  # about four standard errors at the steepest point
    assert qm.simulate_acceptance(50, 1, 0.0, lots=100, rng=0) == 1.0


# --------------------------------------------------- scorecard and cost
def test_scorecard_by_hand():
    recent = make_lots([8, 8, 8], sample_size=200, start="2025-06-10", every=10, supplier="A", part="P-1", disposition=["reject"] * 3)
    prior = make_lots([2, 2, 2], sample_size=200, start="2025-03-10", every=10, supplier="A", part="P-1", disposition=["accept"] * 3)
    other = make_lots([1, 1], sample_size=100, start="2025-06-01", every=29, supplier="B", part="P-2", disposition=["accept"] * 2)
    lots = qm.validate_lots(pd.concat([recent, prior, other], ignore_index=True))  # last lot 2025-06-30
    card = qm.supplier_scorecard(lots, qm.MonitorConfig(baseline_end="2025-06-01", min_baseline_lots=3)).set_index("supplier")
    # Supplier A: 30 defectives in 1,200 units = 25,000 PPM; 3 of 6 lots rejected.
    assert card.loc["A", "ppm"] == pytest.approx(25000.0) and card.loc["A", "lot_rejection_rate"] == pytest.approx(0.5)
    assert card.loc["A", "parts"] == 1 and card.loc["A", "lots"] == 6
    # Last three months (after 2025-03-30): 24 in 600 = 40,000 PPM. The three before: 6 in 600 = 10,000 PPM.
    assert card.loc["A", "ppm_recent"] == pytest.approx(40000.0) and card.loc["A", "ppm_prior"] == pytest.approx(10000.0)
    # z = (0.04 - 0.01) / sqrt(0.025 * 0.975 * (1/600 + 1/600)) = 0.03 / 0.009014 = 3.328
    assert card.loc["A", "trend_z"] == pytest.approx(3.328, abs=1e-3) and card.loc["A", "trend"] == "worsening"
    assert qm.trend_z(24, 600, 6, 600) == pytest.approx(3.328, abs=1e-3)
    # The jump to 8 in 200 against a baseline of 1% is an open alert for A; B has no earlier period to compare with.
    assert card.loc["A", "open_alerts"] == 1 and card.loc["A", "series_monitored"] == 1
    assert card.loc["B", "open_alerts"] == 0 and card.loc["B", "trend"] == "n/a" and card.loc["B", "ppm"] == pytest.approx(10000.0)
    assert card.index[0] == "A"  # worst first


def test_cost_of_poor_quality_by_hand():
    lots = qm.validate_lots(pd.DataFrame({
        "date": ["2025-01-05", "2025-01-12", "2025-01-19", "2025-01-08"], "supplier": ["A", "A", "A", "B"], "part": ["P1"] * 4,
        "lot_size": [1000, 1000, 1000, 500], "sample_size": [100, 100, 100, 50], "defectives": [1, 3, 10, 0],
        "disposition": ["accept", "accept", "reject", "accept"]}))
    costs = qm.CostInputs(defective_unit=5.0, rejected_lot=200.0, escaped_unit=50.0)
    cost = qm.cost_of_poor_quality(lots, costs).set_index("supplier")
    # A: 14 defectives found x 5 = 70; one rejected lot x 200 = 200.
    # Accepted lots of A show 4 defectives in 200 inspected = 2%; 900 + 900 uninspected units x 2% = 36 escapes x 50 = 1,800.
    assert cost.loc["A", "found_cost"] == pytest.approx(70.0) and cost.loc["A", "rejected_lot_cost"] == pytest.approx(200.0)
    assert cost.loc["A", "escaped_defectives"] == pytest.approx(36.0) and cost.loc["A", "escape_cost"] == pytest.approx(1800.0)
    assert cost.loc["A", "total_cost"] == pytest.approx(2070.0)
    assert cost.loc["B", "total_cost"] == 0.0 and cost.index[0] == "A"
    assert qm.cost_of_poor_quality(lots, costs, by="part")["total_cost"].iloc[0] == pytest.approx(2070.0)
    with pytest.raises(ValueError):
        qm.CostInputs(-1.0, 0.0, 0.0)
    with pytest.raises(TypeError):
        qm.CostInputs()  # no default costs: they must be supplied


# ------------------------------------------- sample data and evaluation
def test_sample_generator_is_deterministic_and_plainly_invented(sample):
    again = qm.generate_sample_data()
    pd.testing.assert_frame_equal(sample.lots, again.lots)
    pd.testing.assert_frame_equal(sample.truth, again.truth)
    assert not qm.generate_sample_data(seed=8).lots.equals(sample.lots)

    lots, truth = sample.lots, sample.truth
    assert lots["supplier"].str.fullmatch(r"Supplier \d\d").all() and lots["supplier"].nunique() == 36
    assert 150 <= len(truth) <= 300 and len(truth) == len(lots.groupby(["supplier", "part"]))
    months = (lots["date"].max() - lots["date"].min()).days / 30.44
    assert 18 <= months <= 24
    assert lots["sample_size"].nunique() > 50 and (lots["sample_size"] <= lots["lot_size"]).all()
    assert set(truth["event"]) == {"stable", "jump", "drift", "bad_lot"} and (truth["event"] == "stable").mean() > 0.6
    # Every injected event starts after the baseline period, and stable series carry no dates.
    end = qm.baseline_end(lots)
    events = truth[truth["event"] != "stable"]
    assert (events["start_date"] >= end).all() and truth.loc[truth["event"] == "stable", "start_date"].isna().all()
    assert (events["shifted_rate"] > events["base_rate"]).all()
    assert qm.validate_lots(lots).equals(lots)  # the sample passes its own validation unchanged


def test_methods_are_measured_against_the_injected_events(sample, outcomes):
    table = evaluate.detection_performance(outcomes=outcomes).set_index("method")
    assert list(table.index) == list(evaluate.METHODS)
    events = int((sample.truth["event"] != "stable").sum())
    assert (table["events"] == events).all()
    default, three_sigma, combined = table.loc[DEFAULT], table.loc["3-sigma limit only"], table.loc["Combined (all five)"]
    assert default["detected"] > 0.6 and default["median_lots_to_detect"] >= 1
    # The trade-off the README reports: the exact limit raises far fewer false alarms than the 3-sigma limit,
    # and the default rules fewer than the combined set, which in turn detects at least as much as any one rule.
    assert table.loc["Exact limit only", "false_alarms_per_1000_lots"] < 0.5 * three_sigma["false_alarms_per_1000_lots"]
    assert default["stable_series_with_alarm"] < 0.5 * combined["stable_series_with_alarm"]
    assert combined["detected"] >= table.loc[["3-sigma limit only", "CUSUM", "EWMA"], "detected"].max()

    by_event = evaluate.detection_by_event(outcomes=outcomes)
    assert set(by_event["event"]) == {"jump", "drift", "bad_lot"} and by_event["events"].sum() == events * len(evaluate.METHODS)
    bad_lots = by_event[(by_event["event"] == "bad_lot") & (by_event["detected"] > 0)]
    assert (bad_lots["median_lots_to_detect"] == 1).all()  # a single bad lot is caught on that lot or not at all
    # A stable series cannot be "detected", and its alarms are all false alarms.
    stable = outcomes[outcomes["event"] == "stable"]
    assert not stable["detected"].any()
    info = evaluate.summary(sample)
    assert info["series"] == len(sample.truth) and sum(info["events"].values()) == events
    accuracy = evaluate.change_point_accuracy(sample)
    assert accuracy["events"] > 5 and accuracy["median_error_lots"] <= 3
    real = evaluate.alert_precision(sample)
    assert real["alerts"] == len(qm.alerts(sample.lots)) == real["matching_an_event"] + real["false_alarms"]
    assert real["share_matching"] > 0.5


# ---------------------------------------------------- reports and CLI
def test_reports_build(small):
    costs = qm.CostInputs(4.0, 250.0, 15.0)
    html = qm.build_report(small.lots, costs=costs, note="Simulated data")
    assert html.startswith("<!doctype html>") and "Incoming quality report" in html and "Simulated data" in html
    for heading in ("Open alerts", "Supplier scorecard", "Defect Pareto", "Cost of poor quality (estimate)", "Reading this report"):
        assert heading in html
    assert "<svg" in html and "http" not in html  # self-contained: no scripts, images or links to fetch
    assert "Cost of poor quality" not in qm.build_report(small.lots)

    alert = qm.alerts(small.lots, status="open").iloc[0]
    page = qm.build_chart_page(small.lots, alert["supplier"], alert["part"], note="Simulated data")
    assert f"Control chart: {alert['supplier']} / {alert['part']}" in page and "Flagged lots" in page and "<svg" in page
    assert alert["sentence"].split(":")[0] in page
    with pytest.raises(ValueError, match="no lots"):
        qm.build_chart_page(small.lots, "Supplier 99", "P-0")


def test_cli_subcommands_run(tmp_path, small, capsys):
    data = tmp_path / "data"
    qm.save_sample(small, data)
    loaded = qm.load_lots(data)
    pd.testing.assert_frame_equal(loaded, small.lots, check_dtype=False)  # the CSV round trip keeps every value
    alert = qm.alerts(small.lots, status="open").iloc[0]
    out = {name: tmp_path / name for name in ("rates.csv", "alerts.csv", "chart.html", "pareto.csv", "scorecard.csv", "oc.csv",
                                              "cost.csv", "report.html", "detection.csv", "events.csv", "seeds.csv")}

    assert main(["sample", "--out", str(tmp_path / "fresh"), "--seed", "2"]) == 0
    assert (tmp_path / "fresh" / "lots.csv").exists() and (tmp_path / "fresh" / "truth.csv").exists()
    assert main(["rates", "--data", str(data), "--by", "supplier,month", "--out", str(out["rates.csv"])]) == 0
    assert main(["alerts", "--data", str(data), "--out", str(out["alerts.csv"])]) == 0
    assert main(["alerts", "--data", str(data / "lots.csv"), "--by", "supplier", "--kind", "u", "--rules", "cusum,ewma",
                 "--baseline-end", "2025-09-01", "--as-of", "2026-06-30"]) == 0
    assert main(["chart", "--data", str(data), "--supplier", alert["supplier"], "--part", alert["part"], "--out", str(out["chart.html"])]) == 0
    assert main(["pareto", "--data", str(data), "--supplier", alert["supplier"], "--out", str(out["pareto.csv"])]) == 0
    assert main(["scorecard", "--data", str(data), "--out", str(out["scorecard.csv"])]) == 0
    assert main(["plan", "--aql", "0.01", "--ltpd", "0.06", "--out", str(out["oc.csv"])]) == 0
    assert main(["plan", "--n", "80", "--c", "2", "--aql", "0.01", "--ltpd", "0.08"]) == 0
    assert main(["cost", "--data", str(data), "--defective-unit", "4", "--rejected-lot", "250", "--escaped-unit", "15",
                 "--out", str(out["cost.csv"])]) == 0
    assert main(["report", "--data", str(data), "--out", str(out["report.html"]), "--note", "Simulated data"]) == 0
    assert main(["evaluate", "--data", str(data), "--out", str(out["detection.csv"]), "--events-out", str(out["events.csv"])]) == 0
    printed = capsys.readouterr().out
    assert "Smallest plan meeting both risks: inspect n = 110 units" in printed and "Not real data" in printed
    assert "false_alarms_per_1000_lots" in printed and "open alert" in printed

    written = pd.read_csv(out["alerts.csv"])
    assert len(written) == len(qm.alerts(small.lots)) and {"status", "rules", "change_date", "rate_before", "rate_after"} <= set(written)
    assert len(pd.read_csv(out["scorecard.csv"])) == small.lots["supplier"].nunique()
    assert list(pd.read_csv(out["detection.csv"])["method"]) == list(evaluate.METHODS)
    assert "<svg" in out["chart.html"].read_text(encoding="utf-8") and "Open alerts" in out["report.html"].read_text(encoding="utf-8")

    # Problems are reported as one line and a non-zero exit code, not a traceback.
    assert main(["alerts", "--data", str(tmp_path / "missing.csv")]) == 1
    pd.DataFrame({"date": ["2025-01-01"], "supplier": ["S"]}).to_csv(tmp_path / "bad.csv", index=False)
    assert main(["rates", "--data", str(tmp_path / "bad.csv")]) == 1
    assert main(["plan", "--n", "80"]) == 1
    assert main(["report", "--data", str(data), "--defective-unit", "4"]) == 1
    assert "error:" in capsys.readouterr().err


def test_seed_check_and_public_api():
    runs = evaluate.seed_check([2], qm.MonitorConfig())
    assert list(runs["method"]) == list(evaluate.METHODS) and (runs["seed"] == 2).all()
    short = evaluate.seed_summary(runs)
    assert short["seeds"].eq(1).all() and short["detected_mean"].between(0, 1).all()
    assert qm.__version__ == "0.1.0"
    for name in qm.__all__:
        assert hasattr(qm, name), name
