# SupplyLens Quality Monitor

**Incoming quality monitoring: which supplier's or part's defect rate has really shifted, when it began, and by
how much.**

**[Try the live dashboard](https://supplylens-quality-monitor.streamlit.app)** — runs in your browser on simulated data, nothing to install.

![The Quality Monitor dashboard overview, running on the simulated sample data](docs/dashboard.jpg)

It reads incoming inspection results, one row per inspected lot, and keeps three things up to date:

1. **Rates**: defect rate, PPM and lot rejection rate by supplier, part and month, with a defect Pareto.
2. **Alerts**: control charts with limits fixed from a baseline period, a small set of run rules, and CUSUM and
   EWMA for small sustained shifts. Each alert says which rule fired, when the change most likely began, and the
   rate before and after with an interval.
3. **A supplier scorecard**: PPM, lot rejection rate, open alerts and trend, with an optional cost-of-poor-quality
   estimate from your own unit costs.

It also has a sampling-plan calculator: the operating-characteristic curve and the producer's and consumer's
risk of a single-sampling plan, and the smallest plan that meets stated risks.

The included data is simulated and the supplier names are invented. Results on it show how the methods trade
detection against false alarms; they are not findings about real suppliers. The sampling plans are computed
from the binomial distribution and are not plans to any standard.

## What it does

| Question | Where | Function |
|---|---|---|
| What are the defect rate, PPM and lot rejection rate by supplier, part and month? | **Overview and alerts**, **Supplier scorecard** | `rate_table`, `ppm`, `summarise` |
| Has a supplier-part's defect rate shifted, and which rule says so? | **Overview and alerts** | `monitor`, `alerts`, `MonitorConfig` |
| When did the shift begin, and what was the rate before and after? | **Overview and alerts**, **Control chart** | `alerts` (`change_date`, `rate_before`, `rate_after`), `estimate_change_point` |
| What does the chart for this series look like? | **Control chart** | `p_chart`, `u_chart`, `chart_series`, `build_chart_page` |
| Is there a small shift that no single lot shows? | **Control chart** | `cusum`, `ewma` |
| Which defects account for most of the defectives? | **Defect Pareto** | `defect_pareto` |
| Which suppliers are worst, and are they getting worse? | **Supplier scorecard** | `supplier_scorecard` |
| Roughly what did poor quality cost? | **Supplier scorecard** | `cost_of_poor_quality`, `CostInputs` |
| What does my sampling plan let through, and what is the smallest plan for my risks? | **Sampling plan** | `oc_curve`, `plan_risks`, `find_plan` |
| How often are the alerts right, and how fast? | **Method and limits** | `evaluate.detection_performance`, `seed_check`, `false_alarm_sources`, `oc_check` |

Outputs: the alert list and the scorecard as CSV, a single-file HTML quality report, a single-file HTML control
chart per series, and a command line for all of it.

## Results on the simulated data

36 suppliers, 166 parts and 196 supplier-part series with 20 months of inspection from January 2025 to August
2026: 10,080 lots and 2.2 million units inspected, 1.59% defective (15,911 PPM), 4.6% of lots rejected. Sample
sizes run from 36 to 960 units (median 169). At the baseline rate a typical sample is expected to hold about
two defectives, and for a quarter of the series less than one.

Into 52 of the series one event was injected after the first eight months: 22 sudden jumps in the defect rate
(by a factor of 1.5 to 4; 10 of them put right after two to five months), 16 slow drifts upwards over three to
six months, and 14 single bad lots. The other 144 series are stable. Limits were set from the first six months
(a median of 14 lots per series) and the rules ran on the 14 months after: 187 series could be monitored, 9
had too few baseline lots. The two events on those 9 count as missed.

| Method | Events detected | Jumps | Drifts | Bad lots | Median lots to detection | Median days | False alarms per 1,000 stable lots | Stable series with an alarm |
|---|---|---|---|---|---|---|---|---|
| 3-sigma limit only | 87% | 86% | 81% | 93% | 3.5 | 34 | 10.2 | 29% |
| Run rules (3-sigma, 2 of 3, 8 in a row) | 90% | 86% | 94% | 93% | 3.0 | 34 | 13.2 | 37% |
| CUSUM | 81% | 82% | 81% | 79% | 5.0 | 48 | 1.4 | 4% |
| EWMA | 77% | 82% | 75% | 71% | 4.0 | 35 | 1.6 | 4% |
| Combined (all five) | 90% | 86% | 94% | 93% | 3.0 | 34 | 13.2 | 37% |
| Exact limit only | 73% | 73% | 63% | 86% | 4.0 | 35 | 1.8 | 6% |
| **Exact limit + CUSUM (default)** | **85%** | **82%** | **88%** | **86%** | **5.0** | **39** | **3.0** | **9%** |

Lots and days to detection are medians over the detected jumps and drifts, counted from the first affected lot.
False alarms are counted on the 137 stable, monitored series (5,076 lots), where flagged lots within six lots of
each other are one alarm.

- The 3-sigma limit raises many false alarms on counts this small: 52 on the stable series, against 9 for the
  exact binomial limit at the same nominal level (1.35 per 1,000). Over 14 months, 29% of the stable series were
  flagged at least once by the 3-sigma limit and 6% by the exact limit. On this data adding CUSUM and EWMA to the
  three run rules changed none of the figures.
- Part of the higher detection of the 3-sigma and combined rules is luck: a false alarm that happens to fall
  while an event is in effect counts as a detection.
- The default rules found 44 of the 52 events: 18 of 22 jumps (median 2.5 lots, 14.5 days), 14 of 16 drifts
  (6 lots, 61 days) and 12 of 14 single bad lots. They raised 15 false alarms on the stable series.
- The alert list for the whole period has 61 alerts; 44 were raised while an injected event was in effect and 17
  were false. Of the 35 still open at the end of August 2026, across 25 suppliers, 32 match an event.
- The change date is good for jumps and poor for drifts. For the 18 jumps with an alert the estimate was within
  two lots of the true start in 17 (median error 0 lots). For the 13 drifts whose alert began after the drift did,
  it was within two lots in 4 (median error 4 lots, 40 days): a drift has no single start.
- CUSUM and EWMA use wider settings than the textbook ones. At k = 0.5, h = 5 and an EWMA limit of 3 sigma, each
  flagged 20% of the stable series (6.3 and 6.9 false alarms per 1,000 lots) while detecting 88% of events in a
  median of 4 lots. The defaults (k = 0.75, h = 6, EWMA limit 4) cut that to 4% at the price in the table.
- Where the false alarms come from, measured on seeds 1 to 5 (`evaluate.false_alarm_sources()`), per 1,000
  stable lots:

  | Method | As simulated | No lot-to-lot variation | True rate known | Both |
  |---|---|---|---|---|
  | 3-sigma limit only | 10.4 | 10.2 | 8.1 | 6.6 |
  | Exact limit only | 1.6 | 1.6 | 1.0 | 0.8 |
  | CUSUM | 1.8 | 1.7 | 0.3 | 0.2 |
  | Exact limit + CUSUM | 2.7 | 2.8 | 1.3 | 0.9 |

  The 3-sigma limit is too tight for skewed counts whatever else is done. For CUSUM the main cause is that the
  baseline rate is itself an estimate from about 14 lots.
- The sampling-plan curve agrees with a direct simulation. For the plan n = 80, c = 2, the computed chance of
  acceptance and the share of 20,000 simulated lots accepted differ by at most 0.006 over eight defect rates
  (`evaluate.oc_check(80, 2)`). For an acceptable level of 1%, a level to keep out of 6% and risks of 5% and
  10%, the smallest plan is n = 110, c = 3 (producer's risk 2.5%, consumer's risk 9.8%).

How much do these figures depend on the simulated data? Repeating on 20 simulated data sets, seeds 1 to 20
(`evaluate.seed_check(range(1, 21))`): the default rules detected 81% of events on average (lowest 73%, highest
92%) with 3.2 false alarms per 1,000 stable lots (1.7 to 4.9), and flagged 11% of the stable series (6% to
16%). The 3-sigma limit detected 86% (81% to 94%) with 11.3 false alarms per 1,000 (8.9 to 14.4) and flagged
33% of the stable series; all five rules together 89%, 14.6 and 40%. The default rules raised fewer false
alarms than the 3-sigma limit in all 20, and all five rules together detected more than the default in all 20.
The included data (seed 3) was chosen because it sits close to those averages.

Small shifts and small samples are where it is weak. Pooled over the 20 data sets, the default rules caught 42%
of the jumps that multiplied the rate by 1.5, 70% of those by 2, 84% by 2.5, 89% by 3 and 97% by 4. Where a
sample is expected to hold less than one defective, 72% of jumps and drifts were caught, in a median of 6.5
lots; with three or more, 94% in 4 lots.

These numbers come from simulated counts that are close to binomial. Real inspection data is usually more
variable from lot to lot, so expect more false alarms on real data, and check the alerts against what you know
before trusting the rates.

## Quick start

```bash
git clone https://github.com/MDABDURRAUF/supplylens-quality-monitor.git
cd supplylens-quality-monitor
pip install -e ".[app,dev]"
streamlit run app.py
```

Command line:

```bash
quality-monitor sample --out data
quality-monitor rates --data data --by supplier,month --out rates.csv
quality-monitor alerts --data data --out alerts.csv
quality-monitor chart --data data --supplier "Supplier 23" --part P-1105 --out chart.html
quality-monitor pareto --data data --supplier "Supplier 23"
quality-monitor scorecard --data data --out scorecard.csv
quality-monitor plan --aql 0.01 --ltpd 0.06
quality-monitor plan --n 80 --c 2 --aql 0.01 --ltpd 0.08
quality-monitor cost --data data --defective-unit 4 --rejected-lot 250 --escaped-unit 15
quality-monitor report --data data --out report.html
quality-monitor evaluate --data data --seeds 1-20 --out detection.csv
```

`--data` takes a CSV file of lots or a folder holding `lots.csv`. `--as-of YYYY-MM-DD` replays any earlier date,
`--baseline-end` moves the end of the baseline period, `--rules cusum,ewma` changes which rules raise an alert,
`--kind u` charts defects per unit, and `--by supplier` pools each supplier's parts into one series. Sample
outputs are in [`examples/`](examples).

Python:

```python
import quality_monitor as qm
from quality_monitor import evaluate

lots = qm.load_lots("data")                               # or qm.generate_sample_data().lots
print(qm.rate_table(lots, ["supplier", "month"]).head())  # defect rate, PPM, lot rejection rate

result = qm.monitor(lots)                                 # limits from the baseline, rules on every later lot
alerts = qm.alerts(result)                                # which rule fired, when it began, before and after
print(qm.headline(lots, result, alerts))
print(alerts.loc[0, "sentence"])
chart = result.chart("Supplier 23", "P-1105")             # one series: rate, limits, CUSUM, flags

print(qm.supplier_scorecard(lots, result=result).head())
print(qm.defect_pareto(lots, supplier="Supplier 23"))
print(qm.find_plan(aql=0.01, ltpd=0.06))                  # smallest (n, c) meeting both risks
costs = qm.CostInputs(defective_unit=4, rejected_lot=250, escaped_unit=15)
print(qm.cost_of_poor_quality(lots, costs).head())

sample = qm.generate_sample_data()                        # simulated lots plus the table of injected events
print(evaluate.detection_performance(sample))             # every method scored against the injected events

custom = qm.MonitorConfig(by=("supplier",), kind="u", rules=("exact_limit", "cusum", "ewma"), baseline_end="2025-09-01")
print(qm.alerts(lots, custom, status="open").head())
```

## Input data

One CSV file with one row per inspected lot.

| Column | Required | Meaning |
|---|---|---|
| `date` | yes | Inspection date |
| `supplier` | yes | Who delivered the lot |
| `part` | yes | Part number or name |
| `lot_size` | yes | Units in the lot |
| `sample_size` | yes | Units inspected; at least 1 and no more than `lot_size` |
| `defectives` | yes | Inspected units with at least one defect; no more than `sample_size` |
| `defects` | no | Defects found (a unit can carry several); used by the u-chart; taken as `defectives` when absent |
| `defect_type` | no | The main defect found in the lot; used by the Pareto |
| `disposition` | no | `accept` or `reject`; without it the lot rejection rate is shown as unknown |

The file is validated on load. Problems (a missing column, an unreadable date, more defectives than units
inspected and so on) are reported together with row counts as a `SchemaError`, and nothing is dropped or
repaired silently. A series needs at least 8 lots in the baseline period, and at least one after it, to be
monitored; the others are listed with the reason and still count in the rates, the scorecard and the Pareto.

`sample` also writes `truth.csv`, the table of injected events: one row per series with the kind of event, its
first and last affected lot and the size of the shift. Only `evaluate` reads it.

## How it works

**Baseline and limits.** A series is one supplier and part (or one supplier, or one part). Its centre line is
the defectives divided by the units inspected over the lots before the end of the baseline period, by default
the first six months of the data. The centre line and limits then stay fixed. Later lots are judged against
them and never move them, so a shift cannot hide by dragging the limits along. If the baseline holds no
defectives at all, half a defective is used so that the centre line is not zero.

**p-chart and u-chart.** For a lot with n units inspected, the p-chart has sigma = sqrt(p (1 - p) / n) around
the centre p and limits at p plus and minus 3 sigma, held inside 0 to 1. The u-chart does the same for defects
per unit with sigma = sqrt(u / n). The limits step in and out with each lot's sample size.

**Run rules.** Three, on the lot's distance from the centre line in sigmas: one point beyond 3 sigma; two of
three consecutive points beyond 2 sigma on the same side; eight in a row on the same side of the centre line.
By default only rises in the defect rate are flagged (`direction="both"` adds falls).

**Exact limit.** With a couple of expected defectives per sample the count is far from bell-shaped, and the
3-sigma limit is crossed by chance several times more often than the 1.35 in 1,000 it is meant to give. The
exact limit flags a lot when the binomial chance (Poisson for the u-chart) of a count at least that high, at
the baseline rate, is below 0.00135. The probabilities are summed directly from the distribution.

**CUSUM and EWMA.** Both add up the standardized rates z = (lot rate - centre) / sigma, which puts lots with
different sample sizes on one scale. CUSUM: S = max(0, S + z - k), signalling above h (defaults k = 0.75,
h = 6). The sum is held at 1.5 h, which does not change when it first signals but lets it clear within a few
lots once the rate has recovered. EWMA: E = 0.2 z + 0.8 E, signalling above 4 of its own standard deviations.

**Alerts and the change point.** The default rules are the exact limit and CUSUM. Flagged lots of a series
within six lots of each other form one alert, which stays open while a lot was flagged within the last six
lots. The change date is the most likely single step at or before the first flagged lot: every split of the
series into "before" and "after" is tried and the one under which the counts are most likely is kept. The
rates before and after are the pooled rates either side, with 95% Wilson intervals.

**No leakage.** Limits use only baseline lots, and what is flagged up to a date depends only on lots up to that
date. A test changes every later lot and checks that the limits and the earlier flags do not move.

**Scorecard.** PPM and lot rejection rate over all lots, the number of open alerts, and a trend: the defect
rate of the last three months against the three before, called worsening or improving only when the two differ
by at least two standard errors. There is no overall grade; the columns are not weighed against each other.

**Sampling plans.** A plan (n, c) accepts a lot when at most c of n inspected units are defective. The chance
of acceptance at a given share defective is the binomial P(X <= c). `find_plan` goes through c = 0, 1, 2, ...,
finds the smallest n that keeps the consumer's risk, and stops at the first c that also keeps the producer's
risk; that is the smallest n overall. Nothing is taken from any standard's tables.

**Cost of poor quality.** Defectives found times your cost per defective unit, plus rejected lots times your
cost per rejected lot, plus the defectives estimated to sit in the uninspected part of accepted lots times
your cost per escaped unit. There are no default costs.

**Evaluation.** The simulation records what it injected in a separate table, which only the evaluation reads.
An event counts as detected at the first flagged lot from its first affected lot to its last; a single bad lot
counts only if that lot itself is flagged.

## Limits

- The sample data is simulated and the supplier names are invented. Its counts are binomial with a little
  lot-to-lot variation in the true rate. Real data is usually more variable, and nothing here adjusts the
  limits for that, so real data will give more false alarms than the figures above.
- An alert says the counts are unlikely under the baseline rate. It does not say why. On the included data
  17 of 61 alerts were false.
- Small samples make small shifts slow or impossible to detect. A jump of 1.5 times the rate was caught less
  than half the time, and series with less than one expected defective per sample took a median of 6.5 lots.
- The baseline rate is an estimate from a handful of lots (a median of 14 here), and that is the main source
  of CUSUM false alarms. If the baseline period was unusually good, normal lots afterwards look bad. A shift
  that happened inside the baseline period is built into the limits and is not seen.
- Limits are not reset automatically after a change you have accepted. Move the end of the baseline yourself.
- A series with fewer than 8 baseline lots is not monitored at all (9 of 196 here).
- The change date assumes one sudden step. For a slow drift it lands somewhere along the ramp, a median of 4
  lots from the start on the included data.
- Lots are treated as independent. Seasonal patterns, a change of inspector or gauge, and a changing mix of
  parts inside a pooled supplier series are not modelled.
- The defect Pareto counts each lot under one main defect type. Lots with several defect types are simplified.
- The sampling-plan calculator covers single sampling with the binomial model, which fits when the lot is much
  larger than the sample. It does not claim conformance with any sampling standard.
- The scorecard trend compares two three-month periods and nothing more.
- The cost of poor quality is an estimate from three unit costs. Escapes are inferred from the rate seen in
  accepted lots, not counted, and line stoppages, warranty and lost sales are left out.
- On the 20 simulated data sets detection ranged from 73% to 92%. One data set does not pin the figures down.

## Tests

```bash
pytest
```

Twenty-eight tests: input validation, PPM and rejection rate by hand, p-chart and u-chart limits against
hand-worked numbers, limits that use only the baseline, each run rule on hand-built sequences, the CUSUM and
EWMA recursions by hand, the change point on a clean step, alerts on an obvious shift and on a single bad lot,
few alarms on in-control series, binomial and Poisson probabilities and the operating-characteristic curve by
hand, the plan search against brute force, the curve against a simulation, scorecard and cost by hand, the
sample generator, the method comparison, reports and the command line.

## Related projects

- [SupplyLens](https://github.com/MDABDURRAUF/supplylens): supply chain disruption analytics on purchase orders
- [SupplyLens Supplier Risk](https://github.com/MDABDURRAUF/supplylens-supplier-risk): supplier risk scores, trends and watchlists
- [SupplyLens Early Warning](https://github.com/MDABDURRAUF/supplylens-early-warning): early warning from daily supplier, port and regional signals
- [SupplyLens Compliance Monitor](https://github.com/MDABDURRAUF/supplylens-compliance-monitor): rule checks with findings, evidence and an audit trail

## Author

Md Abdur Rauf — ORCID [0000-0002-5105-9892](https://orcid.org/0000-0002-5105-9892)

## License

MIT. See [LICENSE](LICENSE).
