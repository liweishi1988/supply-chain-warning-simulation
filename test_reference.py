from contextlib import redirect_stdout
from datetime import date, timedelta
from decimal import Decimal
from io import StringIO
import json
from math import isclose
import unittest

from admission_sim import Metrics, calibrate_first_cutoff, calibration_reserve, judge, simulate_cycle
from evaluation import (
    Event, EventCounts, NodeWindow, Warning, forecast_errors, match_events,
    paired_window_metrics, pool_event_counts, seed_summary, window_metrics,
)
from run_demo import demo

DAY = date(2030, 1, 1)


def day(offset):
    return DAY + timedelta(days=offset)


class EvaluationTests(unittest.TestCase):
    def test_windows_yellow_is_positive_and_fpr_uses_nonrisk_only(self):
        w = window_metrics([
            NodeWindow(DAY, "A", True, 1), NodeWindow(DAY, "B", True, 0),
            NodeWindow(DAY, "C", False, 3), NodeWindow(DAY, "D", False, 0),
            NodeWindow(day(1), "D", False, 0),
        ])
        self.assertEqual((w.tp, w.fn, w.fp, w.tn), (1, 1, 1, 2))
        self.assertAlmostEqual(w.fpr, 1/3)
        self.assertAlmostEqual(w.accuracy, 3/5)

    def test_e5_denominator_shape_with_synthetic_labels(self):
        rows = [NodeWindow(day(i), str(j), i * 247 + j < 258, 0)
                for i in range(14) for j in range(247)]
        a = window_metrics(rows)
        self.assertEqual(a.tp + a.fn, 258)
        self.assertEqual(a.fp + a.tn, 3200)
        self.assertEqual(a.tp + a.fp + a.fn + a.tn, 247*14)

    def test_window_cohort_rejects_duplicate_or_mismatched_labels(self):
        a = NodeWindow(DAY, "A", True, 2)
        with self.assertRaises(ValueError):
            window_metrics([a, a])
        with self.assertRaises(ValueError):
            paired_window_metrics([a], [NodeWindow(DAY, "A", False, 2)])

    def test_undefined_rates_are_not_filled_with_zero(self):
        self.assertIsNone(window_metrics([NodeWindow(DAY, "A", True, 1)]).fpr)
        self.assertIsNone(EventCounts(0, 2, 0).f1)
        self.assertEqual(EventCounts(0, 0, 2).f1, 0)
        self.assertIsNone(EventCounts(0, 0, 2).mean_lead)

    def test_event_matching_repeated_warning_and_first_hit(self):
        e = Event("S1", "A", "stockout", day(10))
        mk = lambda i, level=1: Warning(day(i), "A", "stockout", level)
        a = match_events([e], [mk(2), mk(3), mk(6), mk(9), mk(10), mk(11), mk(1, 0)])["stockout"]
        self.assertEqual(a, EventCounts(1, 2, 0, (7,)))
        self.assertEqual(a.mean_lead, 7)

    def test_matching_uses_link_endpoints_at_forecast_origin(self):
        event = Event("S1", "A", "stockout", day(10))
        warnings = [
            Warning(day(3), "route2", "stockout", 3, True),
            Warning(day(5), "route1", "transportation_delay", 1, True),
        ]
        links = {(day(3), "route2"): ("B", "C"), (day(5), "route1"): ("B", "A")}
        a = match_events([event], warnings, links_at_origin=links)
        self.assertEqual(a["stockout"], EventCounts(1, 1, 0, (5,)))
        self.assertEqual(a["transportation_delay"], EventCounts(0, 0, 0, ()))

    def test_first_matching_node_warning_does_not_require_same_type(self):
        event = Event("S1", "A", "stockout", day(10))
        a = match_events([event], [
            Warning(day(4), "A", "transportation_delay", 1),
            Warning(day(5), "A", "stockout", 2),
        ])
        self.assertEqual(a["stockout"], EventCounts(1, 0, 0, (6,)))
        self.assertEqual(a["transportation_delay"], EventCounts(0, 0, 0, ()))

    def test_pool_before_f1_and_sample_sd(self):
        a = pool_event_counts({"stockout": EventCounts(1, 0, 0, (3,)),
                               "supply_contraction": EventCounts(1, 2, 2, (7,))})
        self.assertEqual(a, EventCounts(2, 2, 2, (3, 7)))
        self.assertEqual((a.precision, a.recall, a.f1, a.missed_rate, a.mean_lead), (.5, .5, .5, .5, 5))
        avg, sd = seed_summary([.79, .80, .81])
        self.assertAlmostEqual(avg, .80)
        self.assertAlmostEqual(sd, .01)

    def test_forecast_errors(self):
        rmse, mape = forecast_errors([100, 200], [90, 240], epsilon=0)
        self.assertTrue(isclose(rmse ** 2, 850))
        self.assertAlmostEqual(mape, .15)
        with self.assertRaises(ValueError):
            forecast_errors([10, 20], [10], epsilon=0)


class AdmissionTests(unittest.TestCase):
    stable = Metrics(.10, .80, 5, .08)

    def test_exact_bound_and_no_compensation(self):
        at = judge(self.stable, Metrics(.10, .656, 5, .08))
        self.assertTrue(at.accept)
        self.assertEqual(at.penalty, Decimal(".072"))
        beyond = judge(self.stable, Metrics(.01, .6559, 6, .07))
        self.assertEqual(beyond.reasons, ("penalty_failed",))
        self.assertFalse(judge(self.stable, Metrics(.101, .656, 5, .08)).accept)

    def test_independent_fpr_and_lead_gates(self):
        self.assertEqual(judge(self.stable, Metrics(.09, .81, 4.9, .08)).reasons, ("lead_failed",))
        self.assertEqual(judge(self.stable, Metrics(.09, .81, 5, .081)).reasons, ("fpr_failed",))
        self.assertEqual(judge(self.stable, Metrics(.09, .81, None, .08)).reasons, ("lead_undefined",))
        with self.assertRaises(ValueError):
            Metrics(.10, 80, 5, .08)

    def test_reserve_uses_latest_confirmed_pretraining_origins(self):
        confirmed = {day(i): day(i+7) for i in range(24)}
        confirmed[day(18)] = day(40)
        a = calibration_reserve(confirmed, [day(20)], day(27))
        self.assertEqual(a, tuple(day(i) for i in range(5, 20) if i != 18))
        self.assertIsNone(calibration_reserve(confirmed, [day(12)], day(21)))
        with self.assertRaises(ValueError):
            calibration_reserve(confirmed, [day(20)], day(26))

    def test_calibration_tie_break_and_fallback(self):
        stable = (.40, .60, .80)
        def metric(t):
            return {
                .3: Metrics(None, .7, 4, .1), .5: Metrics(None, .7, 4, .1),
                .48: Metrics(None, .7, 5, .1), .52: Metrics(None, .7, 6, .2),
                .39: Metrics(None, .6, 7, .01),
            }[t]
        self.assertEqual(calibrate_first_cutoff(stable,[.5,.48,.3,.52,.39,.6],metric),(.48,.60,.80))
        self.assertEqual(calibrate_first_cutoff(stable,[.3,.5],metric),(.5,.60,.80))
        self.assertEqual(calibrate_first_cutoff(stable,[.60,.80],metric),stable)
        self.assertEqual(calibrate_first_cutoff(stable,[.3],lambda _: Metrics(None,None,None,.0)),stable)

    def test_calibration_keeps_zero_scores_out_of_candidate_cutoffs(self):
        stable = (.40, .60, .80)
        evaluated = []

        def score(cutoff):
            evaluated.append(cutoff)
            return self.stable

        self.assertEqual(calibrate_first_cutoff(stable, [0.0, .35, .60, 1.0], score),
                         (.35, .60, .80))
        self.assertEqual(calibrate_first_cutoff(stable, [0.0], score), stable)
        self.assertEqual(evaluated, [.35])

    def test_calibration_rejects_stable_cutoff_endpoints(self):
        for cutoffs in [(0, .60, .80), (.40, .60, 1)]:
            with self.subTest(cutoffs=cutoffs), self.assertRaisesRegex(ValueError, "0 < eta1"):
                calibrate_first_cutoff(cutoffs, [.35], lambda _: self.stable)

    def test_cycle_rejects_candidate_cutoff_endpoints(self):
        conf = {day(i): day(i + 7) for i in range(1, 15)}
        for cutoffs in [(0, .60, .80), (.45, .60, 1)]:
            with self.subTest(cutoffs=cutoffs), self.assertRaisesRegex(ValueError, "0 < eta1"):
                simulate_cycle(trigger_on=DAY, as_of=day(21), shadow_confirmations=conf,
                               stable=self.stable, candidate=self.stable,
                               stable_version="S", candidate_version="C",
                               stable_cutoffs=(.40, .60, .80), candidate_cutoffs=cutoffs)

    def test_cycle_confirmation_promotion_rejection_and_cooldown(self):
        conf = {day(i): day(i + 7) for i in range(1,15)}
        conf[day(7)] = day(24)   # A delayed earlier origin can still hold up admission.
        args = dict(trigger_on=DAY, shadow_confirmations=conf, stable=self.stable,
                    stable_version="S", candidate_version="C", other_triggers=[day(6), day(9), day(25)],
                    stable_cutoffs=(.4,.6,.8), candidate_cutoffs=(.45,.6,.8))
        pending = simulate_cycle(as_of=day(23), candidate=self.stable, **args)
        self.assertEqual(pending.status, "pending")
        self.assertIsNone(pending.decision)
        admit = simulate_cycle(as_of=day(24), candidate=self.stable, **args)
        self.assertEqual(admit.logged_triggers, (day(6), day(9)))
        self.assertEqual(admit.operational_version(day(24)), "S")
        self.assertEqual(admit.operational_version(day(25)), "C")
        self.assertEqual(admit.operational_cutoffs(day(24)), (.4,.6,.8))
        self.assertEqual(admit.operational_cutoffs(day(25)), (.45,.6,.8))
        self.assertEqual(admit.next_trigger_eligible_on, day(38))
        reject = simulate_cycle(as_of=day(24), candidate=Metrics(.08,.9,5,.09), **args)
        self.assertEqual(reject.status,"rejected")
        self.assertEqual(reject.operational_version(day(100)),"S")
        self.assertEqual(reject.operational_cutoffs(day(100)),(.4,.6,.8))
        self.assertEqual(reject.next_trigger_eligible_on,day(38))

    def test_reject_unpaired_origin_schedule(self):
        with self.assertRaises(ValueError):
            simulate_cycle(trigger_on=DAY, as_of=day(25), shadow_confirmations={day(1): day(8)},
                           stable=self.stable, candidate=self.stable, stable_version="S", candidate_version="C")


class DemoTests(unittest.TestCase):
    def test_demo_decisions(self):
        out = StringIO()
        with redirect_stdout(out):
            demo()

        pending, promoted, rejected = json.loads(out.getvalue())["cycles"]
        self.assertEqual([pending["status"], promoted["status"], rejected["status"]],
                         ["pending", "promoted", "rejected"])
        self.assertEqual(rejected["decision"]["reasons"], ["fpr_failed"])
        self.assertIsNone(pending["decision"])
        self.assertIsNone(rejected["effective_on"])
        self.assertEqual(date.fromisoformat(promoted["effective_on"]),
                         date.fromisoformat(promoted["decided_on"]) + timedelta(days=1))


if __name__ == "__main__":
    unittest.main()
