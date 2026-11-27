"""Run three admission scenarios on the same synthetic data."""

from dataclasses import asdict
from datetime import date, timedelta
import json

from admission_sim import Metrics, simulate_cycle
from evaluation import (
    Event, NodeWindow, Warning, forecast_errors, match_events, paired_window_metrics, pool_event_counts
)


def demo():
    trigger = date(2030, 1, 1)
    day = lambda k: trigger + timedelta(days=k)
    kinds = {"SIM-A": "stockout", "SIM-B": "supply_contraction", "SIM-C": "demand_anomaly"}
    events = [Event(f"SYNTH-{i}", node, kinds[node], day(onset))
              for i, (node, onset) in enumerate((("SIM-A", 10), ("SIM-B", 13), ("SIM-C", 18)), 1)]
    stable_levels = {("SIM-A", 5): 1, ("SIM-A", 6): 2, ("SIM-B", 8): 1, ("SIM-A", 12): 1}
    candidate_levels = {("SIM-A", 4): 2, ("SIM-B", 7): 1, ("SIM-C", 12): 3}
    high_fpr = {**candidate_levels, ("SIM-A", 12): 1, ("SIM-A", 13): 2}

    def score_input(levels):
        warnings = [Warning(day(i), node, kinds[node], level) for (node, i), level in levels.items()]
        windows = [
            NodeWindow(day(i), node, any(e.node == node and 1 <= (e.onset - day(i)).days <= 7 for e in events),
                       levels.get((node, i), 0))
            for i in range(1, 15) for node in kinds
        ]
        return windows, pool_event_counts(match_events(events, warnings))

    srows, se = score_input(stable_levels)
    crows, ce = score_input(candidate_levels)
    rrows, re = score_input(high_fpr)
    sw, cw = paired_window_metrics(srows, crows)
    _, rw = paired_window_metrics(srows, rrows)
    # One target per node and forecast step.
    ys = [100.0] * (14 * len(kinds) * 7)
    srmse, smape = forecast_errors(ys, [110.0] * len(ys), epsilon=0.0)
    crmse, cmape = forecast_errors(ys, [108.0] * len(ys), epsilon=0.0)
    s = Metrics(smape, se.f1, se.mean_lead, sw.fpr)
    c = Metrics(cmape, ce.f1, ce.mean_lead, cw.fpr)
    r = Metrics(cmape, re.f1, re.mean_lead, rw.fpr)

    # The last synthetic confirmation occurs two days after horizon close.
    confirmations = {day(i): day(i + 7 + (2 if i == 14 else 0)) for i in range(1, 15)}
    inputs = dict(trigger_on=trigger, shadow_confirmations=confirmations, stable=s,
                  stable_version="SIM-STABLE", candidate_version="SIM-CANDIDATE",
                  stable_cutoffs=(.40, .60, .80), candidate_cutoffs=(.45, .60, .80),
                  other_triggers=[day(9), day(12)])
    pending = simulate_cycle(as_of=day(22), candidate=c, **inputs)
    promoted = simulate_cycle(as_of=day(23), candidate=c, **inputs)
    rejected = simulate_cycle(as_of=day(23), candidate=r, **inputs)
    print(json.dumps({
        "provenance": "Synthetic simulation with illustrative inputs",
        "stable": {"window_counts": asdict(sw), "event_counts": asdict(se), "rmse": srmse, "metrics": asdict(s)},
        "candidate": {"window_counts": asdict(cw), "event_counts": asdict(ce), "rmse": crmse, "metrics": asdict(c)},
        "higher_fpr_candidate": {"window_counts": asdict(rw), "event_counts": asdict(re), "metrics": asdict(r)},
        "cycles": [asdict(pending), asdict(promoted), asdict(rejected)],
    }, indent=2, default=str, ensure_ascii=True))


if __name__ == "__main__":
    demo()
