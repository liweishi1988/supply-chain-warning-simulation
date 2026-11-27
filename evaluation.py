"""Evaluation formulas and an example event matcher for the standalone simulation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite, sqrt
from statistics import fmean, stdev
from typing import Iterable, Mapping

HORIZON = 7
EVENT_TYPES = frozenset(("stockout", "supply_contraction", "transportation_delay", "demand_anomaly"))


def _check_level(level: int) -> None:
    if type(level) is not int or not 0 <= level <= 3:
        raise ValueError("Use Normal=0, Yellow=1, Orange=2, or Red=3.")


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@dataclass(frozen=True)
class NodeWindow:
    origin: date
    node: str
    is_risk: bool
    level: int


@dataclass(frozen=True)
class WindowMetrics:
    # This order also matches Appendix Table E5.
    tp: int
    fn: int
    fp: int
    tn: int

    @property
    def accuracy(self) -> float | None:
        return _ratio(self.tp + self.tn, self.tp + self.fn + self.fp + self.tn)

    @property
    def fpr(self) -> float | None:
        return _ratio(self.fp, self.fp + self.tn)


def window_metrics(rows: Iterable[NodeWindow]) -> WindowMetrics:
    """Evaluate one already labeled record per (node, forecast origin)."""
    seen = set()
    tp = fn = fp = tn = 0
    for row in rows:
        _check_level(row.level)
        key = row.origin, row.node
        if key in seen or not row.node or type(row.is_risk) is not bool:
            raise ValueError("Each node-origin needs exactly one Boolean risk label.")
        seen.add(key)
        positive = row.level >= 1
        tp += row.is_risk and positive
        fn += row.is_risk and not positive
        fp += not row.is_risk and positive
        tn += not row.is_risk and not positive
    return WindowMetrics(tp, fn, fp, tn)


def paired_window_metrics(
    stable: Iterable[NodeWindow], candidate: Iterable[NodeWindow]
) -> tuple[WindowMetrics, WindowMetrics]:
    """Require an identical node-origin label set for both versions."""
    s, c = tuple(stable), tuple(candidate)
    a, b = window_metrics(s), window_metrics(c)
    if {(x.origin, x.node, x.is_risk) for x in s} != {(x.origin, x.node, x.is_risk) for x in c}:
        raise ValueError("Stable and candidate must use the same node-origin labels.")
    return a, b


@dataclass(frozen=True)
class EventCounts:
    tp: int
    fp: int
    fn: int
    first_hit_leads: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if any(type(x) is not int or x < 0 for x in (self.tp, self.fp, self.fn)):
            raise ValueError("Event counts must be nonnegative integers.")
        if self.first_hit_leads is not None and (
            len(self.first_hit_leads) != self.tp
            or any(type(x) is not int or not 1 <= x <= HORIZON for x in self.first_hit_leads)
        ):
            raise ValueError("Provide one 1–7 day first-hit lead per hit event, or omit all leads.")

    @property
    def precision(self) -> float | None:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float | None:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float | None:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn) if self.tp + self.fn else None

    @property
    def missed_rate(self) -> float | None:
        return _ratio(self.fn, self.tp + self.fn)

    @property
    def mean_lead(self) -> float | None:
        return fmean(self.first_hit_leads) if self.first_hit_leads else None


def pool_event_counts(by_type: Mapping[str, EventCounts]) -> EventCounts:
    """Pool event counts across types for one seed."""
    if not by_type or not set(by_type) <= EVENT_TYPES:
        raise ValueError("Supply counts keyed by the paper's risk-event types.")
    counts = tuple(by_type.values())
    leads = None
    if all(x.tp == 0 or x.first_hit_leads is not None for x in counts):
        leads = tuple(lead for x in counts for lead in x.first_hit_leads or ())
    return EventCounts(sum(x.tp for x in counts), sum(x.fp for x in counts),
                       sum(x.fn for x in counts), leads)


def seed_summary(values: Iterable[float]) -> tuple[float, float]:
    """Compute the mean and sample SD from unrounded per-seed values."""
    xs = tuple(values)
    if len(xs) < 2 or any(not isfinite(x) for x in xs):
        raise ValueError("Provide at least two finite per-seed values.")
    return fmean(xs), stdev(xs)


@dataclass(frozen=True)
class Event:
    id: str
    node: str
    kind: str
    onset: date


@dataclass(frozen=True)
class Warning:
    origin: date
    target: str
    kind: str
    level: int
    on_link: bool = False


def match_events(
    events: Iterable[Event],
    warnings: Iterable[Warning],
    *,
    links_at_origin: Mapping[tuple[date, str], tuple[str, str]] | None = None,
) -> dict[str, EventCounts]:
    """Match confirmed events by lead time and node or link."""
    cohort = sorted(events, key=lambda e: (e.onset, e.id))
    if (len({e.id for e in cohort}) != len(cohort)
            or any(not e.id or not e.node or e.kind not in EVENT_TYPES for e in cohort)):
        raise ValueError("Expected unique, valid, already merged event labels.")
    first: dict[str, date] = {}
    unmatched: dict[tuple[bool, str, str], set[date]] = {}
    for w in sorted(set(warnings), key=lambda w: (w.origin, w.kind, w.on_link, w.target, w.level)):
        _check_level(w.level)
        if w.kind not in EVENT_TYPES or not w.target:
            raise ValueError("Invalid warning target or event type.")
        if w.level == 0:
            continue
        nodes = (w.target,)
        if w.on_link:
            nodes = (links_at_origin or {}).get((w.origin, w.target), ())
            if len(nodes) != 2:
                raise ValueError("A positive link warning needs its endpoints as observed at the origin.")
        match = next((e for e in cohort if e.node in nodes
                      and 1 <= (e.onset - w.origin).days <= HORIZON), None)
        if match:
            first.setdefault(match.id, w.origin)
        else:
            unmatched.setdefault((w.on_link, w.target, w.kind), set()).add(w.origin)
    output = {}
    for kind in sorted(EVENT_TYPES):
        group = [e for e in cohort if e.kind == kind]
        leads = tuple((e.onset - first[e.id]).days for e in group if e.id in first)
        fp = 0
        for (_, _, k), origins in unmatched.items():
            if k != kind:
                continue
            days = sorted(origins)
            fp += 1 + sum((b - a).days > 1 for a, b in zip(days, days[1:]))
        output[kind] = EventCounts(len(leads), fp, len(group) - len(leads), leads)
    return output


def forecast_errors(
    observed: Iterable[float], predicted: Iterable[float], *, epsilon: float
) -> tuple[float, float]:
    """RMSE and MAPE (proportion) for an aligned, balanced node/step/target grid.

    Provide the smoothing constant explicitly. Equation (15) uses the
    denominator observed + epsilon on nonnegative operational targets.
    """
    if not isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be nonnegative and finite.")
    pairs = list(zip(observed, predicted, strict=True))
    if not pairs or any(not isfinite(a) or not isfinite(p) or a < 0 or a + epsilon <= 0
                        for a, p in pairs):
        raise ValueError("Expected finite, aligned values with positive MAPE denominators.")
    return (sqrt(fmean((a - p) ** 2 for a, p in pairs)),
            fmean(abs(a - p) / (a + epsilon) for a, p in pairs))
