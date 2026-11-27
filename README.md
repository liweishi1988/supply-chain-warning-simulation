# Evaluation and Admission Control

This package illustrates selected evaluation and admission-control procedures from the manuscript using synthetic data. The simulation may be extended in future releases. The manuscript's Code Availability statement covers the full pipeline.

## Run the example

Run these commands from the extracted directory with Python 3.10 or newer. No additional packages are needed.

```sh
python -B run_demo.py
python -B -m unittest -v test_reference
```

`run_demo.py` prints the metrics and decisions as JSON. The three cases show a pending confirmation, promotion at the next forecast origin, and rejection because the candidate raises the false-positive rate.

## Evaluation

**Window metrics (Section IV-A and Appendix Tables E4–E5).** Use one record per node and forecast origin. Normal is negative; Yellow, Orange, and Red are positive. Accuracy uses all windows. FPR uses only non-risk windows: `FP / (FP + TN)`. `paired_window_metrics` checks that both versions use the same labels. Confusion counts are returned in E5 order: TP, FN, FP, TN.

**Event metrics (Section IV-A and Appendix Table F1).** A non-normal warning matches a confirmed event if it is issued 1–7 days before onset for the event's node or a directly associated link. Count each event once and calculate lead time from the first matching warning. Within each seed, pool event counts across types before computing precision, recall, and F1. Pass the unrounded seed-level scores to `seed_summary` for the mean and sample standard deviation.

Pass merged, confirmed event labels and warnings from the evaluation cohort to `match_events`. For link warnings, use the endpoints recorded at the forecast origin. In the simulation, a warning that fits multiple events goes to the earliest eligible onset, with ties broken by event ID. Hits and misses are reported under the confirmed event type. Unmatched warnings are grouped by warning type and node or link, with consecutive days in each group counted as one false-warning episode. F1 is left unset if the cohort has no confirmed events. For an existing event-count ledger, use `EventCounts` and `pool_event_counts` directly.

**Forecast errors.** Pass aligned observations and predictions for the same balanced grid of nodes, forecast steps, and targets to `forecast_errors`. It returns RMSE and proportional MAPE. Supply the smoothing constant explicitly; the example uses zero with positive observations.

## Admission-control simulation

**Calibration (Section III and Appendix Table A2).** The reserve consists of the most recent 14 origins before the new training batch whose seven-day horizons have closed and whose outcomes are confirmed by the trigger. Fewer than 14 eligible origins defer the cycle. Use reserve scores only and exclude those origins from training and replay. The search adjusts the Normal-to-Yellow cutoff using distinct scores strictly between zero and the existing Yellow-to-Orange cutoff (`eta2`); the two higher cutoffs stay fixed. Zero is a valid risk score, but cutoffs must satisfy `0 < eta1 < eta2 < eta3 < 1`. If no cutoff can be evaluated, the stable cutoffs are retained.

**Admission (Algorithm 1 and Appendix E).** The shadow window comprises 14 daily origins from the day after the trigger. A decision can be made only when all seven-day outcomes are confirmed. Supply metrics for both versions from this same cohort. Admission requires:

1. `0.50 * max(0, MAPE_candidate - MAPE_stable) + 0.50 * max(0, F1_stable - F1_candidate) <= 0.072`.
2. Candidate mean warning lead time is at least as long as the stable model's.
3. Candidate window-level FPR is no higher than the stable model's.

Supply MAPE, F1, and FPR as proportions and lead time in days. In the simulation, an undefined metric blocks admission. During validation the stable version stays in service and later triggers are logged. Either decision starts a 14-day cooldown. A promoted model and its cutoffs take effect at the next origin; rejection leaves both unchanged.

The simulation starts with a supplied trigger and paired metrics. It omits model fitting, drift estimation, and production scheduling.
