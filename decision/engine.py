"""High-level DecisionEngine and stateful session manager for Huheng scheduling."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Any

from decision import DEFAULT_SHARED_DIR
from decision.explainer import (
    build_scheduled_items,
    compute_plan_diff,
    explain_work_order,
    format_night_label,
    list_review_items,
)
from decision.io import (
    build_scenario_from_shared,
    load_facility_ranking,
    save_plan,
)
from decision.models import (
    DEFAULT_CREW_PER_NIGHT,
    DEFAULT_HORIZON_NIGHTS,
    PREFERENCE_PROFILES,
    ConstructionFeedback,
    DecisionMetrics,
    DecisionResult,
    DecisionWeights,
    FacilityBlock,
    PlanningScenario,
    RecoveryOption,
    WorkOrder,
)
from decision.solver import SolveOutcome, solve_scenario
from decision.spatial import SpatialConflictAnalyzer
from decision.validator import validate_plan


def compute_metrics(
    scenario: PlanningScenario,
    outcome: SolveOutcome,
    plan_items: tuple,
) -> DecisionMetrics:
    """Compute workbench KPI metrics from a solved schedule."""
    orders = scenario.order_map()
    scheduled_order_ids = {item.order_id for item in plan_items}
    unscheduled = tuple(
        o.order_id for o in scenario.work_orders if o.order_id not in scheduled_order_ids
    )
    high_risk_orders = [o for o in scenario.work_orders if o.level == "high"]
    high_within_48h = 0
    for o in high_risk_orders:
        n = outcome.assignments.get(o.order_id)
        if n is not None and n <= 1:
            high_within_48h += 1

    total_delay = round(sum(item.est_delay_min for item in plan_items), 2)
    avg_delay = round(total_delay / len(plan_items), 2) if plan_items else 0.0

    return DecisionMetrics(
        scheduled_orders=len(scheduled_order_ids),
        total_orders=len(orders),
        scheduled_visits=len(plan_items),
        high_risk_within_48h=high_within_48h,
        total_high_risk=len(high_risk_orders),
        avg_delay_min=avg_delay,
        total_delay_min=total_delay,
        total_cost=round(outcome.total_cost, 2),
        unscheduled_orders=unscheduled,
    )


def suggest_recoveries(
    scenario: PlanningScenario,
    old_assignments: dict[str, int | None] | None = None,
    max_options: int = 5,
) -> tuple[RecoveryOption, ...]:
    """Automatically probe minimal feasible modifications when a scenario is infeasible.

    Search hierarchy (ordered by minimal operational disruption):
      1. Add +1 crew on a single dry night.
      2. Add +1 crew on two dry nights (e.g., 1 extra slot in first 48h + 1 later).
      3. Increase global default_crew by +1 (e.g., 2 -> 3).
      4. Relax a single user-imposed FacilityBlock (if any exist).
    """
    dry_nights = [
        n for n in range(scenario.horizon_nights) if scenario.rain_mm_h[n] <= scenario.rain_limit_mm_h
    ]
    candidates: list[tuple[int, RecoveryOption]] = []
    seen_keys: set[str] = set()

    def try_candidate(
        opt_id: str,
        title: str,
        description: str,
        action: dict[str, Any],
        cand_scenario: PlanningScenario,
        intervention_cost: int,
    ) -> bool:
        if opt_id in seen_keys:
            return False
        outcome = solve_scenario(cand_scenario, old_assignments=old_assignments)
        if not outcome.feasible:
            return False
        items = build_scheduled_items(cand_scenario, outcome.tasks, outcome.assignments)
        val = validate_plan(items, cand_scenario)
        if not val.passed:
            return False
        metrics = compute_metrics(cand_scenario, outcome, items)
        moved = 0
        if old_assignments:
            moved = sum(
                1
                for tid, n in outcome.assignments.items()
                if tid in old_assignments and old_assignments[tid] != n
            )
        seen_keys.add(opt_id)
        candidates.append(
            (
                intervention_cost,
                RecoveryOption(
                    option_id=opt_id,
                    title=title,
                    description=description,
                    action=action,
                    avg_delay_min=metrics.avg_delay_min,
                    total_cost=metrics.total_cost,
                    moved_count=moved,
                ),
            )
        )
        return True

    # 1. Single-night +1 crew (intervention_cost = 1 extra crew-night)
    single_found: list[RecoveryOption] = []
    for n in dry_nights:
        ov = dict(scenario.crew_overrides)
        new_cap = scenario.crew_for_night(n) + 1
        ov[n] = new_cap
        label = format_night_label(scenario, n)
        if try_candidate(
            opt_id=f"crew_night_{n}",
            title=f"{label}增配至 {new_cap} 个作业队",
            description=f"仅在{label}增加 1 个作业队（共 {new_cap} 个），即可满足全部工期与冲突约束。",
            action={"type": "set_crew_override", "night": n, "crew": new_cap},
            cand_scenario=replace(scenario, crew_overrides=ov),
            intervention_cost=1,
        ):
            single_found.append(candidates[-1][1])

    # 2. Two-night +1 crew (intervention_cost = 2 extra crew-nights, only if single-night fails)
    if not single_found:
        for n1, n2 in combinations(dry_nights, 2):
            if len(candidates) >= max_options + 3:
                break
            ov = dict(scenario.crew_overrides)
            c1, c2 = scenario.crew_for_night(n1) + 1, scenario.crew_for_night(n2) + 1
            ov[n1], ov[n2] = c1, c2
            l1, l2 = format_night_label(scenario, n1), format_night_label(scenario, n2)
            try_candidate(
                opt_id=f"crew_nights_{n1}_{n2}",
                title=f"{l1}与{l2}各增配 1 个作业队",
                description=f"在{l1}（{c1}队）和{l2}（{c2}队）各增加 1 个作业队，即可恢复全局可行解。",
                action={"type": "set_crew_overrides", "crew_overrides": {n1: c1, n2: c2}},
                cand_scenario=replace(scenario, crew_overrides=ov),
                intervention_cost=2,
            )

    # 3. Global crew +1 (intervention_cost = len(dry_nights))
    new_global = scenario.default_crew + 1
    try_candidate(
        opt_id=f"crew_global_{new_global}",
        title=f"全局每晚增配至 {new_global} 个作业队",
        description=f"将每晚作业队上限从 {scenario.default_crew} 提高到 {new_global}，可消化全部高风险与续排任务并获得更低延误。",
        action={"type": "set_default_crew", "crew": new_global},
        cand_scenario=replace(scenario, default_crew=new_global),
        intervention_cost=max(3, len(dry_nights)),
    )

    # 4. Relax individual block constraints (if any; intervention_cost = 2)
    names = {f.id: f.name for f in scenario.facilities}
    for idx, blk in enumerate(scenario.blocks):
        remaining = scenario.blocks[:idx] + scenario.blocks[idx + 1 :]
        fname = names.get(blk.facility_id, blk.facility_id)
        nlabel = format_night_label(scenario, blk.night)
        try_candidate(
            opt_id=f"relax_block_{blk.facility_id}_{blk.night}",
            title=f"解除「{nlabel}{fname}不封道」限制",
            description=f"若允许{fname}在{nlabel}封道，可在不增加作业队的情况下满足全部工期。",
            action={"type": "remove_block", "facility_id": blk.facility_id, "night": blk.night},
            cand_scenario=replace(scenario, blocks=remaining),
            intervention_cost=2,
        )

    candidates.sort(key=lambda pair: (pair[0], pair[1].moved_count, pair[1].total_cost, pair[1].avg_delay_min))
    return tuple(opt for _, opt in candidates[:max_options])


class DecisionEngine:
    """Stateful decision & coordination engine backing CLI, Python API, and FastAPI."""

    def __init__(
        self,
        start_date: date | None = None,
        shared_dir: Path = DEFAULT_SHARED_DIR,
        default_crew: int = DEFAULT_CREW_PER_NIGHT,
        horizon_nights: int = DEFAULT_HORIZON_NIGHTS,
        preference: str = "balanced",
        allow_same_facility_same_night: bool = True,
    ) -> None:
        self.shared_dir = Path(shared_dir)
        self.start_date = start_date or date.today()
        self.default_crew = default_crew
        self.horizon_nights = horizon_nights
        self.allow_same_facility_same_night = allow_same_facility_same_night
        self.weights = self._resolve_weights(preference)

        self.crew_overrides: dict[int, int] = {}
        self.blocks: list[FacilityBlock] = []
        self.feedbacks: list[ConstructionFeedback] = []
        self.rain_overrides: dict[int, float] = {}
        self.work_orders_override: list[WorkOrder] | None = None

        self.scenario, self.region_analyzer, self.rain_source = self._rebuild_scenario()
        self.facility_ranking = load_facility_ranking(self.shared_dir)
        self.last_result: DecisionResult | None = None

    @staticmethod
    def _resolve_weights(preference: str | DecisionWeights) -> DecisionWeights:
        if isinstance(preference, DecisionWeights):
            return preference
        if preference not in PREFERENCE_PROFILES:
            valid = ", ".join(sorted(PREFERENCE_PROFILES))
            raise ValueError(f"Unknown preference '{preference}'. Choose from: {valid}")
        return PREFERENCE_PROFILES[preference]

    def _rebuild_scenario(self) -> tuple[PlanningScenario, SpatialConflictAnalyzer | None, str]:
        return build_scenario_from_shared(
            self.start_date,
            shared_dir=self.shared_dir,
            default_crew=self.default_crew,
            crew_overrides=self.crew_overrides,
            blocks=self.blocks,
            feedbacks=self.feedbacks,
            rain_overrides=self.rain_overrides,
            work_orders_override=self.work_orders_override,
            horizon_nights=self.horizon_nights,
            allow_same_facility_same_night=self.allow_same_facility_same_night,
            weights=self.weights,
        )

    def reset(self, start_date: date | None = None, default_crew: int | None = None) -> DecisionResult:
        """Reset all dynamic constraints, sensor overrides, and feedback to baseline."""
        if start_date is not None:
            self.start_date = start_date
        if default_crew is not None:
            self.default_crew = default_crew
        self.crew_overrides.clear()
        self.blocks.clear()
        self.feedbacks.clear()
        self.rain_overrides.clear()
        self.work_orders_override = None
        self.weights = PREFERENCE_PROFILES["balanced"]
        self.last_result = None
        return self.generate_plan()

    def _run(
        self,
        *,
        old_assignments: dict[str, int | None] | None = None,
        trigger_description: str = "",
        direct_order_ids: set[str] | None = None,
        direct_facilities: set[str] | None = None,
        persist_to_shared: bool = False,
        out_path: Path | None = None,
    ) -> DecisionResult:
        self.scenario, self.region_analyzer, self.rain_source = self._rebuild_scenario()
        outcome = solve_scenario(self.scenario, old_assignments=old_assignments)
        items = build_scheduled_items(self.scenario, outcome.tasks, outcome.assignments)
        validation = validate_plan(items, self.scenario)
        metrics = compute_metrics(self.scenario, outcome, items)
        feasible = outcome.feasible and validation.passed

        diff = None
        if old_assignments is not None:
            diff = compute_plan_diff(
                self.scenario,
                outcome.tasks,
                old_assignments,
                outcome.assignments,
                trigger_description=trigger_description,
                direct_order_ids=direct_order_ids,
                direct_facilities=direct_facilities,
            )

        recoveries: tuple[RecoveryOption, ...] = ()
        if not feasible:
            recoveries = suggest_recoveries(self.scenario, old_assignments=old_assignments)

        overdue_labels = tuple(t.label for t in outcome.overdue_tasks)
        if feasible:
            explanation = (
                diff.summary
                if diff is not None
                else (
                    f"已生成 {self.scenario.start_date.isoformat()} 起 7 晚最优排班："
                    f"排入 {metrics.scheduled_orders}/{metrics.total_orders} 张工单（共 {metrics.scheduled_visits} 次施工），"
                    f"高风险 48 小时内动工 {metrics.high_risk_within_48h}/{metrics.total_high_risk}，"
                    f"平均延误 {metrics.avg_delay_min:.2f} 分钟，全部约束校验通过。"
                )
            )
        else:
            explanation = (
                f"当前约束下无完全可行解，以下任务无法按期完成：{'、'.join(overdue_labels) or '存在规则冲突'}。"
                + (
                    f"已自动计算 {len(recoveries)} 套可行恢复建议（首推：{recoveries[0].title}）。"
                    if recoveries
                    else "建议放宽临时封道限制或增加作业队数量。"
                )
            )

        result = DecisionResult(
            feasible=feasible,
            start_date=self.scenario.start_date.isoformat(),
            plan=items,
            assignments=outcome.assignments,
            overdue_tasks=overdue_labels,
            metrics=metrics,
            validation=validation,
            diff=diff,
            recovery_options=recoveries,
            explanation=explanation,
        )
        self.last_result = result

        if feasible and (persist_to_shared or out_path is not None):
            save_plan(items, path=out_path, shared_dir=self.shared_dir)

        return result

    def generate_plan(
        self,
        *,
        persist_to_shared: bool = False,
        out_path: Path | None = None,
    ) -> DecisionResult:
        """Compute initial optimal 7-night plan from current scenario."""
        return self._run(persist_to_shared=persist_to_shared, out_path=out_path)

    # ------------------------------------------------------------------
    # Dynamic Replanning Scenario 1: Operational Constraints / Crew / Rain
    # ------------------------------------------------------------------
    def replan_with_constraints(
        self,
        *,
        add_blocks: list[FacilityBlock] | None = None,
        remove_blocks: list[tuple[str, int]] | None = None,
        default_crew: int | None = None,
        crew_overrides: dict[int, int] | None = None,
        rain_overrides: dict[int, float] | None = None,
        preference: str | DecisionWeights | None = None,
        persist_to_shared: bool = False,
    ) -> DecisionResult:
        """Scenario 1: Apply operational constraints (e.g. '周五晚南浦大桥不能封道') and replan."""
        if self.last_result is None:
            self.generate_plan()
        old_assignments = dict(self.last_result.assignments) if self.last_result else None

        names = {f.id: f.name for f in self.scenario.facilities}
        triggers: list[str] = []
        direct_facs: set[str] = set()

        if add_blocks:
            existing = {(b.facility_id, b.night) for b in self.blocks}
            for blk in add_blocks:
                if blk.facility_id not in names:
                    raise ValueError(f"Unknown facility_id '{blk.facility_id}'")
                if not (0 <= blk.night < self.horizon_nights):
                    raise ValueError(f"night must be in [0, {self.horizon_nights - 1}], got {blk.night}")
                if (blk.facility_id, blk.night) not in existing:
                    self.blocks.append(blk)
                    existing.add((blk.facility_id, blk.night))
                direct_facs.add(blk.facility_id)
                triggers.append(
                    f"加入约束「{format_night_label(self.scenario, blk.night)}{names[blk.facility_id]}不封道」"
                )

        if remove_blocks:
            rm_set = set(remove_blocks)
            self.blocks = [b for b in self.blocks if (b.facility_id, b.night) not in rm_set]
            for fid, n in remove_blocks:
                triggers.append(f"解除「{format_night_label(self.scenario, n)}{names.get(fid, fid)}不封道」")

        if default_crew is not None:
            if default_crew < 1:
                raise ValueError("default_crew must be >= 1")
            self.default_crew = default_crew
            triggers.append(f"每晚默认作业队调整为 {default_crew}")

        if crew_overrides:
            for n, cap in crew_overrides.items():
                if cap < 1:
                    raise ValueError(f"crew for night {n} must be >= 1")
                self.crew_overrides[int(n)] = int(cap)
                triggers.append(f"{format_night_label(self.scenario, int(n))}作业队调整为 {cap}")

        if rain_overrides:
            for n, mm_h in rain_overrides.items():
                self.rain_overrides[int(n)] = float(mm_h)
                triggers.append(
                    f"{format_night_label(self.scenario, int(n))}降雨更新为 {float(mm_h):.1f} mm/h"
                )

        if preference is not None:
            self.weights = self._resolve_weights(preference)
            triggers.append(f"决策偏好切换为 {self.weights.name}")

        return self._run(
            old_assignments=old_assignments,
            trigger_description="；".join(triggers) or "更新调度约束",
            direct_facilities=direct_facs,
            persist_to_shared=persist_to_shared,
        )

    # ------------------------------------------------------------------
    # Dynamic Replanning Scenario 2: New / Updated Sensor Work Order Data
    # ------------------------------------------------------------------
    def replan_with_work_order_update(
        self,
        work_order: WorkOrder | dict[str, Any],
        *,
        auto_recover: bool = False,
        default_crew: int | None = None,
        crew_overrides: dict[int, int] | None = None,
        persist_to_shared: bool = False,
    ) -> DecisionResult:
        """Scenario 2: Ingest newly fused sensor data (e.g. W010 severity -> 1.00) and replan."""
        if self.last_result is None:
            self.generate_plan()
        old_assignments = dict(self.last_result.assignments) if self.last_result else None

        wo = work_order if isinstance(work_order, WorkOrder) else WorkOrder.from_dict(work_order)
        if wo.facility_id not in self.scenario.facility_map():
            raise ValueError(f"Unknown facility_id '{wo.facility_id}'")

        current_orders = list(
            self.work_orders_override
            if self.work_orders_override is not None
            else self.scenario.work_orders
        )
        replaced = False
        for idx, existing in enumerate(current_orders):
            if existing.order_id == wo.order_id:
                current_orders[idx] = wo
                replaced = True
                break
        if not replaced:
            current_orders.append(wo)
        self.work_orders_override = current_orders

        if default_crew is not None:
            self.default_crew = default_crew
        if crew_overrides:
            for n, cap in crew_overrides.items():
                self.crew_overrides[int(n)] = int(cap)

        action_word = "更新" if replaced else "新增"
        trigger = f"{action_word}工单 {wo.order_id}（严重度 {wo.severity:.2f}，置信度 {wo.confidence:.2f}）"
        result = self._run(
            old_assignments=old_assignments,
            trigger_description=trigger,
            direct_order_ids={wo.order_id},
            persist_to_shared=persist_to_shared,
        )

        if not result.feasible and auto_recover and result.recovery_options:
            best_opt = result.recovery_options[0]
            result = self.apply_recovery_option(
                best_opt,
                old_assignments=old_assignments,
                trigger_description=f"{trigger}，并自动采用恢复方案「{best_opt.title}」",
                direct_order_ids={wo.order_id},
                persist_to_shared=persist_to_shared,
            )
        return result

    # ------------------------------------------------------------------
    # Dynamic Replanning Scenario 3: Construction Outcome Feedback (3+ Visits)
    # ------------------------------------------------------------------
    def replan_with_feedback(
        self,
        feedback: ConstructionFeedback | dict[str, Any],
        *,
        auto_recover: bool = False,
        default_crew: int | None = None,
        crew_overrides: dict[int, int] | None = None,
        persist_to_shared: bool = False,
    ) -> DecisionResult:
        """Scenario 3: Record construction outcome (e.g. 'W008没修好，还是高风险') and continue scheduling."""
        if self.last_result is None:
            self.generate_plan()
        old_assignments = dict(self.last_result.assignments) if self.last_result else None

        fb = (
            feedback
            if isinstance(feedback, ConstructionFeedback)
            else ConstructionFeedback(
                order_id=str(feedback["order_id"]),
                visit=int(feedback.get("visit", 1)),
                residual_severity=float(feedback["residual_severity"]),
                completed_night=(
                    int(feedback["completed_night"])
                    if feedback.get("completed_night") is not None
                    else None
                ),
                note=str(feedback.get("note", "")),
            )
        )

        if fb.order_id not in self.scenario.order_map():
            raise ValueError(f"Unknown order_id '{fb.order_id}'")

        # If completed_night wasn't provided, lock to its previously planned night when available
        if fb.completed_night is None and old_assignments is not None:
            tid = fb.order_id if fb.visit == 1 else f"{fb.order_id}-{fb.visit}"
            prev_night = old_assignments.get(tid)
            if prev_night is not None:
                fb = replace(fb, completed_night=prev_night)

        # Upsert feedback for (order_id, visit)
        self.feedbacks = [
            existing
            for existing in self.feedbacks
            if not (existing.order_id == fb.order_id and existing.visit == fb.visit)
        ]
        self.feedbacks.append(fb)

        if default_crew is not None:
            self.default_crew = default_crew
        if crew_overrides:
            for n, cap in crew_overrides.items():
                self.crew_overrides[int(n)] = int(cap)

        trigger = (
            f"登记施工反馈：{fb.order_id} 第 {fb.visit} 次施工后剩余严重度 {fb.residual_severity:.2f}"
            + (f"（{fb.note}）" if fb.note else "")
        )
        result = self._run(
            old_assignments=old_assignments,
            trigger_description=trigger,
            direct_order_ids={fb.order_id},
            persist_to_shared=persist_to_shared,
        )

        if not result.feasible and auto_recover and result.recovery_options:
            best_opt = result.recovery_options[0]
            result = self.apply_recovery_option(
                best_opt,
                old_assignments=old_assignments,
                trigger_description=f"{trigger}，并自动采用恢复方案「{best_opt.title}」",
                direct_order_ids={fb.order_id},
                persist_to_shared=persist_to_shared,
            )
        return result

    def apply_recovery_option(
        self,
        option: RecoveryOption,
        *,
        old_assignments: dict[str, int | None] | None = None,
        trigger_description: str = "",
        direct_order_ids: set[str] | None = None,
        persist_to_shared: bool = False,
    ) -> DecisionResult:
        """Apply a selected RecoveryOption and re-solve cleanly."""
        act = option.action
        act_type = act.get("type")
        if act_type == "set_crew_override":
            self.crew_overrides[int(act["night"])] = int(act["crew"])
        elif act_type == "set_crew_overrides":
            for n, cap in act["crew_overrides"].items():
                self.crew_overrides[int(n)] = int(cap)
        elif act_type == "set_default_crew":
            self.default_crew = int(act["crew"])
        elif act_type == "remove_block":
            fid, n = str(act["facility_id"]), int(act["night"])
            self.blocks = [b for b in self.blocks if not (b.facility_id == fid and b.night == n)]
        else:
            raise ValueError(f"Unsupported recovery action type: {act_type}")

        return self._run(
            old_assignments=old_assignments,
            trigger_description=trigger_description or f"采纳恢复方案「{option.title}」",
            direct_order_ids=direct_order_ids,
            persist_to_shared=persist_to_shared,
        )

    # ------------------------------------------------------------------
    # Explainability & Review Queries
    # ------------------------------------------------------------------
    def explain_order(self, order_id: str) -> dict[str, Any]:
        if self.last_result is None:
            self.generate_plan()
        assert self.last_result is not None
        return explain_work_order(
            order_id, self.scenario, self.last_result.plan, self.facility_ranking
        )

    def get_reviews(self) -> list[dict[str, Any]]:
        if self.last_result is None:
            self.generate_plan()
        assert self.last_result is not None
        return list_review_items(self.scenario, self.last_result.plan, self.facility_ranking)

    def get_spatial_report(self) -> dict[str, Any]:
        names = {f.id: f.name for f in self.scenario.facilities}
        if self.region_analyzer is not None:
            return self.region_analyzer.summary_report(names)
        return {
            "near_km_threshold": None,
            "detours": {},
            "pairs": [],
            "conflicts": {k: list(v) for k, v in self.scenario.conflicts.items()},
        }

    # ------------------------------------------------------------------
    # Decision Analysis Suite (Postponement, Contingencies, Preferences)
    # ------------------------------------------------------------------
    def analyze_postponement(self) -> list[dict[str, Any]]:
        """Evaluate the disruption & delay impact of blocking each facility on each scheduled night."""
        if self.last_result is None:
            self.generate_plan()
        assert self.last_result is not None
        base_assign = self.last_result.assignments
        base_avg_delay = self.last_result.metrics.avg_delay_min
        names = {f.id: f.name for f in self.scenario.facilities}

        # Identify (facility_id, night) pairs actively used in the current plan
        active_pairs: list[tuple[str, int]] = sorted(
            {
                (self.scenario.order_map()[item.order_id].facility_id, base_assign[item.task_id])
                for item in self.last_result.plan
                if base_assign.get(item.task_id) is not None
            },
            key=lambda x: (x[1], x[0]),
        )

        rows: list[dict[str, Any]] = []
        for fid, night in active_pairs:
            cand = replace(
                self.scenario,
                blocks=self.scenario.blocks + (FacilityBlock(fid, night, "改期敏感性分析"),),
            )
            out = solve_scenario(cand, old_assignments=base_assign)
            items = build_scheduled_items(cand, out.tasks, out.assignments)
            metrics = compute_metrics(cand, out, items)
            moved = sum(
                1
                for tid, n in out.assignments.items()
                if tid in base_assign and base_assign[tid] != n
            )
            rows.append(
                {
                    "facility_id": fid,
                    "facility_name": names[fid],
                    "night": night,
                    "night_label": format_night_label(self.scenario, night),
                    "feasible": out.feasible,
                    "moved_count": moved,
                    "avg_delay_min": metrics.avg_delay_min,
                    "delay_delta_min": round(metrics.avg_delay_min - base_avg_delay, 2),
                    "overdue_tasks": [t.label for t in out.overdue_tasks],
                }
            )
        return rows

    def analyze_contingencies(self) -> list[dict[str, Any]]:
        """Pre-compute contingency plans for sudden rainstorms or crew shortages on dry nights."""
        if self.last_result is None:
            self.generate_plan()
        assert self.last_result is not None
        base_assign = self.last_result.assignments

        contingencies: list[dict[str, Any]] = []
        for n in range(self.scenario.horizon_nights):
            if self.scenario.rain_mm_h[n] > self.scenario.rain_limit_mm_h:
                continue
            label = format_night_label(self.scenario, n)

            # Event A: Sudden heavy rain (5.0 mm/h) on night n
            rain_list = list(self.scenario.rain_mm_h)
            rain_list[n] = 5.0
            rain_sc = replace(self.scenario, rain_mm_h=tuple(rain_list))
            rain_out = solve_scenario(rain_sc, old_assignments=base_assign)
            rain_items = build_scheduled_items(rain_sc, rain_out.tasks, rain_out.assignments)
            rain_metrics = compute_metrics(rain_sc, rain_out, rain_items)
            rain_rec = (
                [] if rain_out.feasible else [r.title for r in suggest_recoveries(rain_sc, base_assign, max_options=2)]
            )
            contingencies.append(
                {
                    "event": f"{label}突发暴雨（5.0 mm/h）",
                    "type": "rainstorm",
                    "night": n,
                    "feasible_without_extra_crew": rain_out.feasible,
                    "avg_delay_min": rain_metrics.avg_delay_min,
                    "overdue_tasks": [t.label for t in rain_out.overdue_tasks],
                    "recommended_recoveries": rain_rec,
                }
            )

            # Event B: Crew shortage (-1 crew) on night n (when crew > 1)
            if self.scenario.crew_for_night(n) > 1:
                ov = dict(self.scenario.crew_overrides)
                ov[n] = self.scenario.crew_for_night(n) - 1
                crew_sc = replace(self.scenario, crew_overrides=ov)
                crew_out = solve_scenario(crew_sc, old_assignments=base_assign)
                crew_items = build_scheduled_items(crew_sc, crew_out.tasks, crew_out.assignments)
                crew_metrics = compute_metrics(crew_sc, crew_out, crew_items)
                contingencies.append(
                    {
                        "event": f"{label}作业队减员（仅 {ov[n]} 队可用）",
                        "type": "crew_shortage",
                        "night": n,
                        "feasible_without_extra_crew": crew_out.feasible,
                        "avg_delay_min": crew_metrics.avg_delay_min,
                        "overdue_tasks": [t.label for t in crew_out.overdue_tasks],
                        "recommended_recoveries": (
                            []
                            if crew_out.feasible
                            else [r.title for r in suggest_recoveries(crew_sc, base_assign, max_options=2)]
                        ),
                    }
                )
        return contingencies

    def compare_preferences(self) -> list[dict[str, Any]]:
        """Compare optimal plans under all built-in decision preference profiles."""
        results: list[dict[str, Any]] = []
        for name, weights in PREFERENCE_PROFILES.items():
            sc = replace(self.scenario, weights=weights)
            out = solve_scenario(sc)
            items = build_scheduled_items(sc, out.tasks, out.assignments)
            metrics = compute_metrics(sc, out, items)
            results.append(
                {
                    "preference": name,
                    "weights": weights.to_dict(),
                    "feasible": out.feasible,
                    "metrics": metrics.to_dict(),
                    "first_night_orders": [
                        f"{it.order_id}(第{it.visit}次)"
                        for it in items
                        if out.assignments.get(it.task_id) == 0
                    ],
                }
            )
        return results

    def state_snapshot(self) -> dict[str, Any]:
        """Serialize current session configuration and constraints."""
        return {
            "start_date": self.start_date.isoformat(),
            "horizon_nights": self.horizon_nights,
            "default_crew": self.default_crew,
            "crew_overrides": dict(self.crew_overrides),
            "blocks": [b.to_dict() for b in self.blocks],
            "feedbacks": [f.to_dict() for f in self.feedbacks],
            "rain_mm_h": list(self.scenario.rain_mm_h),
            "rain_limit_mm_h": self.scenario.rain_limit_mm_h,
            "rain_source": self.rain_source,
            "preference": self.weights.name,
            "allow_same_facility_same_night": self.allow_same_facility_same_night,
        }
