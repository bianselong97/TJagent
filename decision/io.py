"""Data loading, schema validation, and JSON serialization for shared/ contracts."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from decision import DEFAULT_SHARED_DIR
from decision.models import (
    DEFAULT_CREW_PER_NIGHT,
    DEFAULT_HORIZON_NIGHTS,
    ConstructionFeedback,
    DecisionWeights,
    Facility,
    FacilityBlock,
    PlanningScenario,
    ScheduledItem,
    TrafficConfig,
    WeatherConfig,
    WorkOrder,
)
from decision.spatial import SpatialConflictAnalyzer
from decision.weather import resolve_night_rainfall


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def load_facilities(shared_dir: Path = DEFAULT_SHARED_DIR) -> tuple[Facility, ...]:
    raw = read_json(shared_dir / "facilities.json")
    return tuple(Facility.from_dict(item) for item in raw)


def load_work_orders(shared_dir: Path = DEFAULT_SHARED_DIR) -> tuple[WorkOrder, ...]:
    raw = read_json(shared_dir / "work_orders.json")
    return tuple(WorkOrder.from_dict(item) for item in raw)


def load_traffic(shared_dir: Path = DEFAULT_SHARED_DIR) -> TrafficConfig:
    return TrafficConfig.from_dict(read_json(shared_dir / "traffic.json"))


def load_weather(shared_dir: Path = DEFAULT_SHARED_DIR) -> WeatherConfig:
    return WeatherConfig.from_dict(read_json(shared_dir / "weather.json"))


def load_facility_ranking(shared_dir: Path = DEFAULT_SHARED_DIR) -> list[dict[str, Any]]:
    path = shared_dir / "facility_ranking.json"
    if not path.exists():
        return []
    return list(read_json(path))


def load_region_analyzer(
    facilities: tuple[Facility, ...],
    shared_dir: Path = DEFAULT_SHARED_DIR,
) -> SpatialConflictAnalyzer | None:
    map_path = shared_dir / "region_map.json"
    if not map_path.exists():
        return None
    geojson = read_json(map_path)
    return SpatialConflictAnalyzer(geojson, [f.id for f in facilities])


def load_plan(path: Path | None = None, shared_dir: Path = DEFAULT_SHARED_DIR) -> list[ScheduledItem]:
    target = path or (shared_dir / "plan.json")
    raw = read_json(target)
    return [ScheduledItem.from_dict(item) for item in raw]


def save_plan(
    items: tuple[ScheduledItem, ...] | list[ScheduledItem],
    path: Path | None = None,
    shared_dir: Path = DEFAULT_SHARED_DIR,
) -> Path:
    target = path or (shared_dir / "plan.json")
    write_json(target, [item.to_dict() for item in items])
    return target


def build_scenario_from_shared(
    start_date: date,
    shared_dir: Path = DEFAULT_SHARED_DIR,
    *,
    default_crew: int = DEFAULT_CREW_PER_NIGHT,
    crew_overrides: dict[int, int] | None = None,
    blocks: tuple[FacilityBlock, ...] | list[FacilityBlock] = (),
    feedbacks: tuple[ConstructionFeedback, ...] | list[ConstructionFeedback] = (),
    rain_overrides: dict[int, float] | None = None,
    work_orders_override: tuple[WorkOrder, ...] | list[WorkOrder] | None = None,
    horizon_nights: int = DEFAULT_HORIZON_NIGHTS,
    allow_same_facility_same_night: bool = True,
    weights: DecisionWeights | None = None,
) -> tuple[PlanningScenario, SpatialConflictAnalyzer | None, str]:
    """Assemble a complete PlanningScenario from shared/ data files."""
    facilities = load_facilities(shared_dir)
    work_orders = (
        tuple(work_orders_override)
        if work_orders_override is not None
        else load_work_orders(shared_dir)
    )
    traffic = load_traffic(shared_dir)
    weather = load_weather(shared_dir)
    analyzer = load_region_analyzer(facilities, shared_dir)

    if analyzer is not None:
        conflicts = analyzer.conflict_matrix()
    else:
        conflicts = {f.id: f.neighbors for f in facilities}

    rain_mm_h, rain_source = resolve_night_rainfall(
        weather, start_date, horizon_nights=horizon_nights, overrides=rain_overrides
    )

    scenario = PlanningScenario(
        start_date=start_date,
        facilities=facilities,
        work_orders=work_orders,
        conflicts=conflicts,
        traffic=traffic,
        rain_mm_h=rain_mm_h,
        rain_limit_mm_h=weather.limit_mm_h,
        horizon_nights=horizon_nights,
        default_crew=default_crew,
        crew_overrides=dict(crew_overrides or {}),
        blocks=tuple(blocks),
        feedbacks=tuple(feedbacks),
        allow_same_facility_same_night=allow_same_facility_same_night,
        weights=weights or DecisionWeights(),
    )
    return scenario, analyzer, rain_source
