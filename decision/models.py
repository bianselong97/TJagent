"""Strongly typed domain models for the Huheng decision & coordination system."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, time, timedelta
from typing import Any

# Default domain rules (aligned with 数据对齐清单 & 沪衡 Poster)
DEFAULT_HORIZON_NIGHTS = 7
DEFAULT_WORK_START = time(0, 0)
DEFAULT_WORK_END = time(5, 0)
HIGH_SEVERITY_THRESHOLD = 0.70
MEDIUM_SEVERITY_THRESHOLD = 0.40
CONFIDENCE_REVIEW_THRESHOLD = 0.60
SEVERITY_REDUCTION_PER_VISIT = 0.50
HIGH_RISK_DUE_NIGHT_INDEX = 1  # Night 0 (tonight) or Night 1 (tomorrow night) -> within 48h
DEFAULT_CREW_PER_NIGHT = 2
MODALITIES = ("visual", "audio", "vibration")


def round_half_up(value: float, digits: int = 2) -> float:
    """Deterministic half-up rounding to avoid banker's-rounding drift."""
    scale = 10**digits
    return math.floor(value * scale + 0.5) / scale


def severity_level(severity: float) -> str:
    """Classify severity score in [0, 1] into 'high', 'medium', or 'low'."""
    if severity >= HIGH_SEVERITY_THRESHOLD:
        return "high"
    if severity >= MEDIUM_SEVERITY_THRESHOLD:
        return "medium"
    return "low"


@dataclass(frozen=True)
class Facility:
    """A managed urban transport facility (tunnel, bridge, or elevated road)."""

    id: str
    type: str
    name: str
    neighbors: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Facility:
        return cls(
            id=str(data["id"]),
            type=str(data["type"]),
            name=str(data["name"]),
            neighbors=tuple(str(n) for n in data.get("neighbors", ())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "name": self.name,
            "neighbors": list(self.neighbors),
        }


@dataclass(frozen=True)
class ModalityEvidence:
    """Single-modality perception evidence attached to a work order."""

    score: float
    note: str
    figure: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ModalityEvidence | None:
        if data is None:
            return None
        return cls(
            score=float(data["score"]),
            note=str(data.get("note", "")),
            figure=data.get("figure"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"score": self.score, "note": self.note}
        if self.figure is not None:
            out["figure"] = self.figure
        return out


@dataclass(frozen=True)
class WorkOrder:
    """Fused perception work order conforming to shared/work_orders.json."""

    order_id: str
    facility_id: str
    defect_type: str
    severity: float
    confidence: float
    evidence: dict[str, ModalityEvidence | None]
    need_review: bool

    @property
    def level(self) -> str:
        return severity_level(self.severity)

    @property
    def available_modalities(self) -> list[str]:
        return [m for m in MODALITIES if self.evidence.get(m) is not None]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkOrder:
        raw_ev = data.get("evidence") or {}
        evidence = {m: ModalityEvidence.from_dict(raw_ev.get(m)) for m in MODALITIES}
        return cls(
            order_id=str(data["order_id"]),
            facility_id=str(data["facility_id"]),
            defect_type=str(data["defect_type"]),
            severity=float(data["severity"]),
            confidence=float(data["confidence"]),
            evidence=evidence,
            need_review=bool(data["need_review"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "facility_id": self.facility_id,
            "defect_type": self.defect_type,
            "severity": self.severity,
            "confidence": self.confidence,
            "evidence": {
                m: (self.evidence[m].to_dict() if self.evidence.get(m) is not None else None)
                for m in MODALITIES
            },
            "need_review": self.need_review,
        }


@dataclass(frozen=True)
class TrafficConfig:
    """BPR traffic delay model parameters from shared/traffic.json."""

    free_flow_min: float = 12.0
    alpha: float = 0.15
    beta: float = 4.0
    lanes: int = 2
    lanes_closed: int = 1
    load: dict[str, float] = field(default_factory=dict)
    weekday_factor: tuple[float, ...] = (1.05, 1.0, 1.0, 1.03, 1.0, 1.12, 1.15)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrafficConfig:
        return cls(
            free_flow_min=float(data.get("free_flow_min", 12.0)),
            alpha=float(data.get("alpha", 0.15)),
            beta=float(data.get("beta", 4.0)),
            lanes=int(data.get("lanes", 2)),
            lanes_closed=int(data.get("lanes_closed", 1)),
            load={str(k): float(v) for k, v in data.get("load", {}).items()},
            weekday_factor=tuple(float(x) for x in data.get("weekday_factor", (1.0,) * 7)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "free_flow_min": self.free_flow_min,
            "alpha": self.alpha,
            "beta": self.beta,
            "lanes": self.lanes,
            "lanes_closed": self.lanes_closed,
            "load": dict(self.load),
            "weekday_factor": list(self.weekday_factor),
        }


@dataclass(frozen=True)
class WeatherConfig:
    """Rain threshold and forecast/scenario precipitation data from shared/weather.json."""

    limit_mm_h: float = 2.0
    scenario_mm_h: tuple[float, ...] = (0.0, 0.4, 0.0, 3.2, 0.0, 0.0, 0.8)
    forecast: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WeatherConfig:
        return cls(
            limit_mm_h=float(data.get("limit_mm_h", 2.0)),
            scenario_mm_h=tuple(float(x) for x in data.get("scenario_mm_h", (0.0,) * 7)),
            forecast=data.get("forecast"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "limit_mm_h": self.limit_mm_h,
            "scenario_mm_h": list(self.scenario_mm_h),
            "forecast": self.forecast,
        }


@dataclass(frozen=True)
class DecisionWeights:
    """Multi-objective cost weights supporting customizable decision preferences."""

    name: str = "balanced"
    delay_weight: float = 1.0
    wait_weight: float = 0.6
    late_penalty: float = 1000.0
    change_penalty: float = 3.0
    skip_high_penalty: float = 100_000.0
    skip_medium_penalty: float = 10_000.0
    skip_low_penalty: float = 40.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "delay_weight": self.delay_weight,
            "wait_weight": self.wait_weight,
            "late_penalty": self.late_penalty,
            "change_penalty": self.change_penalty,
            "skip_high_penalty": self.skip_high_penalty,
            "skip_medium_penalty": self.skip_medium_penalty,
            "skip_low_penalty": self.skip_low_penalty,
        }


PREFERENCE_PROFILES: dict[str, DecisionWeights] = {
    "balanced": DecisionWeights(name="balanced"),
    "delay_first": DecisionWeights(
        name="delay_first", delay_weight=3.0, wait_weight=0.25, change_penalty=2.0
    ),
    "risk_first": DecisionWeights(
        name="risk_first", delay_weight=0.5, wait_weight=2.0, change_penalty=2.0
    ),
    "stability_first": DecisionWeights(
        name="stability_first", delay_weight=1.0, wait_weight=0.6, change_penalty=12.0
    ),
}


@dataclass(frozen=True)
class ConstructionFeedback:
    """Post-visit field inspection feedback triggering follow-up repair visits."""

    order_id: str
    visit: int
    residual_severity: float
    completed_night: int | None = None
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "visit": self.visit,
            "residual_severity": self.residual_severity,
            "completed_night": self.completed_night,
            "note": self.note,
        }


@dataclass(frozen=True)
class MaintenanceTask:
    """A single-night maintenance visit derived from a work order (and optional feedback)."""

    task_id: str
    order_id: str
    facility_id: str
    visit: int
    severity: float
    after_task_id: str | None = None
    expected_residual: float = 0.0
    due_night: int | None = None  # Soft/hard deadline night index (e.g. 1 for 48h high risk)
    min_night: int = 0
    pinned_night: int | None = None
    from_feedback: bool = False
    feedback_note: str = ""

    @property
    def level(self) -> str:
        return severity_level(self.severity)

    @property
    def required(self) -> bool:
        return self.level != "low" or self.after_task_id is not None

    @property
    def label(self) -> str:
        return self.order_id if self.visit == 1 else f"{self.order_id} 第 {self.visit} 次"


@dataclass(frozen=True)
class FacilityBlock:
    """Operational block prohibiting a facility from closing on a specific night."""

    facility_id: str
    night: int
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"facility_id": self.facility_id, "night": self.night, "reason": self.reason}


@dataclass(frozen=True)
class PlanningScenario:
    """Complete input specification for a single optimization run."""

    start_date: date
    facilities: tuple[Facility, ...]
    work_orders: tuple[WorkOrder, ...]
    conflicts: dict[str, tuple[str, ...]]
    traffic: TrafficConfig
    rain_mm_h: tuple[float, ...]
    rain_limit_mm_h: float = 2.0
    horizon_nights: int = DEFAULT_HORIZON_NIGHTS
    default_crew: int = DEFAULT_CREW_PER_NIGHT
    crew_overrides: dict[int, int] = field(default_factory=dict)
    blocks: tuple[FacilityBlock, ...] = ()
    feedbacks: tuple[ConstructionFeedback, ...] = ()
    allow_same_facility_same_night: bool = True
    weights: DecisionWeights = field(default_factory=DecisionWeights)

    def work_day(self, night: int) -> date:
        """Calendar date of the 00:00–05:00 work window for evening index `night`."""
        return self.start_date + timedelta(days=night + 1)

    def crew_for_night(self, night: int) -> int:
        return self.crew_overrides.get(night, self.default_crew)

    def blocked_pairs(self) -> set[tuple[str, int]]:
        return {(b.facility_id, b.night) for b in self.blocks}

    def is_night_open(self, facility_id: str, night: int) -> bool:
        if not (0 <= night < self.horizon_nights):
            return False
        if self.rain_mm_h[night] > self.rain_limit_mm_h:
            return False
        return (facility_id, night) not in self.blocked_pairs()

    def facility_map(self) -> dict[str, Facility]:
        return {f.id: f for f in self.facilities}

    def order_map(self) -> dict[str, WorkOrder]:
        return {o.order_id: o for o in self.work_orders}


@dataclass(frozen=True)
class ScheduledItem:
    """One scheduled maintenance visit conforming to shared/plan.json."""

    order_id: str
    visit: int
    start: str
    end: str
    lanes_closed: int
    est_delay_min: float
    reasons: tuple[str, ...]
    review_points: tuple[str, ...]

    @property
    def task_id(self) -> str:
        return self.order_id if self.visit == 1 else f"{self.order_id}-{self.visit}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "visit": self.visit,
            "start": self.start,
            "end": self.end,
            "lanes_closed": self.lanes_closed,
            "est_delay_min": self.est_delay_min,
            "reasons": list(self.reasons),
            "review_points": list(self.review_points),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScheduledItem:
        return cls(
            order_id=str(data["order_id"]),
            visit=int(data.get("visit", 1)),
            start=str(data["start"]),
            end=str(data["end"]),
            lanes_closed=int(data["lanes_closed"]),
            est_delay_min=float(data["est_delay_min"]),
            reasons=tuple(str(r) for r in data.get("reasons", ())),
            review_points=tuple(str(r) for r in data.get("review_points", ())),
        )


@dataclass(frozen=True)
class ValidationReport:
    """Result of independent hard-rule validation on a generated plan."""

    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    checked_items: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "checked_items": self.checked_items,
        }


@dataclass(frozen=True)
class PlanChange:
    """A single task-level difference between a previous plan and a new plan."""

    task_id: str
    order_id: str
    visit: int
    facility_id: str
    facility_name: str
    change_type: str  # "moved" | "added" | "removed"
    old_night: int | None
    new_night: int | None
    old_date: str | None
    new_date: str | None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "order_id": self.order_id,
            "visit": self.visit,
            "facility_id": self.facility_id,
            "facility_name": self.facility_name,
            "change_type": self.change_type,
            "old_night": self.old_night,
            "new_night": self.new_night,
            "old_date": self.old_date,
            "new_date": self.new_date,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PlanDiff:
    """Structured comparison between an old schedule and a replanned schedule."""

    changes: tuple[PlanChange, ...]
    moved_count: int
    added_count: int
    removed_count: int
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "changes": [c.to_dict() for c in self.changes],
            "moved_count": self.moved_count,
            "added_count": self.added_count,
            "removed_count": self.removed_count,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class RecoveryOption:
    """An automatically verified action to restore feasibility when constraints conflict."""

    option_id: str
    title: str
    description: str
    action: dict[str, Any]
    avg_delay_min: float
    total_cost: float
    moved_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "option_id": self.option_id,
            "title": self.title,
            "description": self.description,
            "action": dict(self.action),
            "avg_delay_min": self.avg_delay_min,
            "total_cost": self.total_cost,
            "moved_count": self.moved_count,
        }


@dataclass(frozen=True)
class DecisionMetrics:
    """KPI summary displayed on the Huheng workbench and returned by APIs."""

    scheduled_orders: int
    total_orders: int
    scheduled_visits: int
    high_risk_within_48h: int
    total_high_risk: int
    avg_delay_min: float
    total_delay_min: float
    total_cost: float
    unscheduled_orders: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scheduled_orders": self.scheduled_orders,
            "total_orders": self.total_orders,
            "scheduled_visits": self.scheduled_visits,
            "high_risk_within_48h": self.high_risk_within_48h,
            "total_high_risk": self.total_high_risk,
            "avg_delay_min": self.avg_delay_min,
            "total_delay_min": self.total_delay_min,
            "total_cost": self.total_cost,
            "unscheduled_orders": list(self.unscheduled_orders),
        }


@dataclass(frozen=True)
class DecisionResult:
    """Complete output of a planning or replanning call."""

    feasible: bool
    start_date: str
    plan: tuple[ScheduledItem, ...]
    assignments: dict[str, int | None]
    overdue_tasks: tuple[str, ...]
    metrics: DecisionMetrics
    validation: ValidationReport
    diff: PlanDiff | None = None
    recovery_options: tuple[RecoveryOption, ...] = ()
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "start_date": self.start_date,
            "plan": [item.to_dict() for item in self.plan],
            "assignments": dict(self.assignments),
            "overdue_tasks": list(self.overdue_tasks),
            "metrics": self.metrics.to_dict(),
            "validation": self.validation.to_dict(),
            "diff": self.diff.to_dict() if self.diff is not None else None,
            "recovery_options": [opt.to_dict() for opt in self.recovery_options],
            "explanation": self.explanation,
        }
