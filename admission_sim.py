"""Reference simulation of Algorithm 1's calibration and admission logic."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from math import isfinite
from typing import Callable, Iterable, Mapping

from evaluation import HORIZON

SHADOW_ORIGINS = 14
CALIBRATION_ORIGINS = 14
COOLDOWN_DAYS = 14
BETA = Decimal("0.50")
TOLERANCE = Decimal("0.072")
CutoffVector = tuple[float, float, float]


def _validate_cutoffs(cuts: CutoffVector) -> None:
    if len(cuts) != 3 or not 0 < cuts[0] < cuts[1] < cuts[2] < 1:
        raise ValueError("Warning cutoffs must satisfy 0 < eta1 < eta2 < eta3 < 1.")


def calibration_reserve(
    confirmed_on: Mapping[date, date], new_training: Iterable[date], trigger_on: date
) -> tuple[date, ...] | None:
    """The latest 14 eligible origins strictly before the training batch.

    Select before drawing replay; exclude returned origins from replay. An
    insufficient reserve defers the cycle. Dates are discrete daily origins.
    """
    new = set(new_training)
    if not new:
        raise ValueError("Expected a newly confirmed candidate-training batch.")
    if any((closed - o).days < HORIZON for o, closed in confirmed_on.items()):
        raise ValueError("Confirmation cannot precede the seven-day horizon close.")
    if any(o not in confirmed_on or confirmed_on[o] > trigger_on for o in new):
        raise ValueError("Candidate training can only use outcomes confirmed by the trigger.")
    eligible = sorted(o for o, d in confirmed_on.items() if o < min(new) and d <= trigger_on)
    return tuple(eligible[-CALIBRATION_ORIGINS:]) if len(eligible) >= CALIBRATION_ORIGINS else None


@dataclass(frozen=True)
class Metrics:
    mape: float | None
    f1: float | None
    mean_lead: float | None
    fpr: float | None

    def __post_init__(self) -> None:
        for name, x, hi in (
            ("MAPE", self.mape, None), ("F1", self.f1, 1),
            ("lead", self.mean_lead, HORIZON), ("FPR", self.fpr, 1),
        ):
            lo = 1 if name == "lead" else 0
            if x is not None and (not isfinite(x) or x < lo or (hi is not None and x > hi)):
                raise ValueError(f"Invalid {name}; use proportions for MAPE, F1, and FPR.")


def calibrate_first_cutoff(
    stable: CutoffVector,
    distinct_reserve_scores: Iterable[float],
    evaluate_on_reserve: Callable[[float], Metrics],
) -> CutoffVector:
    """Select the Normal-to-Yellow cutoff using scores and metrics from the confirmed reserve."""
    _validate_cutoffs(stable)
    eta1, eta2, eta3 = stable
    scores = set(distinct_reserve_scores)
    if any(not isfinite(x) or not 0 <= x <= 1 for x in scores):
        raise ValueError("Expected finite candidate risk scores in [0, 1].")
    best = None
    for x in sorted(scores):
        if not 0 < x < eta2:
            continue
        metrics = evaluate_on_reserve(x)
        if metrics.f1 is None or metrics.fpr is None:
            continue
        distance = abs(Decimal(str(x)) - Decimal(str(eta1)))
        if best is None:
            best = (x, metrics, distance)
            continue
        y, incumbent, old_distance = best
        if (metrics.f1, -metrics.fpr) != (incumbent.f1, -incumbent.fpr):
            wins = (metrics.f1, -metrics.fpr) > (incumbent.f1, -incumbent.fpr)
        elif (metrics.mean_lead is not None and incumbent.mean_lead is not None
              and metrics.mean_lead != incumbent.mean_lead):
            wins = metrics.mean_lead > incumbent.mean_lead
        else:
            wins = (-distance, x) > (-old_distance, y)
        if wins:
            best = (x, metrics, distance)
    return stable if best is None else (best[0], eta2, eta3)


@dataclass(frozen=True)
class Admission:
    accept: bool
    penalty: Decimal | None
    penalty_ok: bool | None
    lead_ok: bool | None
    fpr_ok: bool | None
    reasons: tuple[str, ...]


def judge(stable: Metrics, candidate: Metrics) -> Admission:
    """Check the penalty, lead time, and FPR. Missing metrics block admission."""
    s = (stable.mape, stable.f1, stable.mean_lead, stable.fpr)
    c = (candidate.mape, candidate.f1, candidate.mean_lead, candidate.fpr)
    lead_ok = None if s[2] is None or c[2] is None else c[2] >= s[2]
    fpr_ok = None if s[3] is None or c[3] is None else c[3] <= s[3]
    penalty = None
    if all(x is not None for x in (*s[:2], *c[:2])):
        sm, sf, cm, cf = (Decimal(str(x)) for x in (*s[:2], *c[:2]))
        penalty = BETA * max(0, cm - sm) + (1 - BETA) * max(0, sf - cf)
    penalty_ok = None if penalty is None else penalty <= TOLERANCE
    reasons = tuple(
        name + ("_undefined" if flag is None else "_failed")
        for name, flag in (("penalty", penalty_ok), ("lead", lead_ok), ("fpr", fpr_ok))
        if flag is not True
    )
    return Admission(not reasons, penalty, penalty_ok, lead_ok, fpr_ok, reasons)


@dataclass(frozen=True)
class Cycle:
    status: str
    eligible_on: date
    decided_on: date | None
    effective_on: date | None
    next_trigger_eligible_on: date | None
    current_version: str
    candidate_version: str
    logged_triggers: tuple[date, ...]
    decision: Admission | None
    stable_cutoffs: CutoffVector | None
    candidate_cutoffs: CutoffVector | None

    def operational_version(self, day: date) -> str:
        return self.candidate_version if self.effective_on and day >= self.effective_on else self.current_version

    def operational_cutoffs(self, day: date) -> CutoffVector | None:
        return self.candidate_cutoffs if self.effective_on and day >= self.effective_on else self.stable_cutoffs


def simulate_cycle(
    *,
    trigger_on: date,
    as_of: date,
    shadow_confirmations: Mapping[date, date],
    stable: Metrics,
    candidate: Metrics,
    stable_version: str,
    candidate_version: str,
    stable_cutoffs: CutoffVector | None = None,
    candidate_cutoffs: CutoffVector | None = None,
    other_triggers: Iterable[date] = (),
) -> Cycle:
    """Run one cycle with paired metrics, waiting for all shadow confirmations."""
    if as_of < trigger_on or not stable_version or not candidate_version or stable_version == candidate_version:
        raise ValueError("Expected a trigger at or before as_of and distinct nonempty version IDs.")
    if (stable_cutoffs is None) != (candidate_cutoffs is None):
        raise ValueError("Supply both cutoff vectors or neither.")
    if stable_cutoffs is not None:
        assert candidate_cutoffs is not None
        stable_cutoffs, candidate_cutoffs = tuple(stable_cutoffs), tuple(candidate_cutoffs)
        _validate_cutoffs(stable_cutoffs)
        _validate_cutoffs(candidate_cutoffs)
        if candidate_cutoffs[1:] != stable_cutoffs[1:]:
            raise ValueError("The candidate inherits both higher stable cutoffs.")
    expected = {trigger_on + timedelta(days=k) for k in range(1, SHADOW_ORIGINS + 1)}
    if set(shadow_confirmations) != expected:
        raise ValueError("Expected 14 consecutive daily shadow origins beginning after the trigger.")
    if any((confirmed - origin).days < HORIZON for origin, confirmed in shadow_confirmations.items()):
        raise ValueError("Shadow outcomes cannot be confirmed before their horizon closes.")
    ready = max(shadow_confirmations.values())
    log = tuple(sorted({d for d in other_triggers if trigger_on < d <= as_of}))
    if as_of < ready:
        return Cycle("pending", ready, None, None, None, stable_version, candidate_version, log, None,
                     stable_cutoffs, candidate_cutoffs)
    decision = judge(stable, candidate)
    effective = as_of + timedelta(days=1) if decision.accept else None
    return Cycle("promoted" if decision.accept else "rejected", ready, as_of, effective,
                 as_of + timedelta(days=COOLDOWN_DAYS),
                 stable_version, candidate_version, log, decision, stable_cutoffs, candidate_cutoffs)
