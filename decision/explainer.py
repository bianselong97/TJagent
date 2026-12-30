"""Human-readable Chinese explanations, review points, and causal replanning diffs."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from decision.models import (
    CONFIDENCE_REVIEW_THRESHOLD,
    DEFAULT_WORK_END,
    DEFAULT_WORK_START,
    MODALITIES,
    MaintenanceTask,
    PlanChange,
    PlanDiff,
    PlanningScenario,
    ScheduledItem,
    WorkOrder,
)
from decision.traffic import TrafficDelayModel

WEEKDAY_ZH = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

DEFECT_ZH = {
    "crack": "裂缝",
    "spalling": "剥落",
    "pothole": "坑槽",
    "joint_damage": "伸缩缝损伤",
    "equipment_noise": "风机异响",
    "water_leakage": "渗水",
}

INDIRECT_DEFECT_NOTES = {
    "spalling": "裂缝模型不能确认剥落，需要核对现场记录。",
    "pothole": "裂缝模型不能确认坑槽，需要核对路面记录。",
    "joint_damage": "裂缝模型不能确认伸缩缝损伤，需要检查接缝。",
    "water_leakage": "目前没有渗水专用检测，需要现场检查渗水和排水设备。",
}

DEFAULT_MODALITY_ZH = {"visual": "图像", "audio": "敲击回波", "vibration": "振动"}
FAN_MODALITY_ZH = {"visual": "图像", "audio": "风机声音", "vibration": "轴承振动"}
FAN_DEFECT_TYPES = frozenset({"equipment_noise", "water_leakage"})


def format_night_label(scenario: PlanningScenario, night: int) -> str:
    """Format evening index `night` as e.g. '周四晚 (12/24)'."""
    evening_date = scenario.start_date + timedelta(days=night)
    return f"{WEEKDAY_ZH[evening_date.weekday()]}晚 ({evening_date.strftime('%m/%d')})"


def build_review_points(order: WorkOrder) -> tuple[str, ...]:
    """Explain why `order` requires manual review, covering all 6 agreed review rules."""
    if not order.need_review:
        return ()

    available = {m: order.evidence[m] for m in MODALITIES if order.evidence.get(m) is not None}
    scores = [ev.score for ev in available.values() if ev is not None]
    low_conf_msg = (
        f"置信度只有 {order.confidence:.2f}，低于 {CONFIDENCE_REVIEW_THRESHOLD:.2f}。"
    )

    points: list[str] = []
    if order.confidence < CONFIDENCE_REVIEW_THRESHOLD and scores and (max(scores) - min(scores) >= 0.50):
        notes = "；".join(ev.note for ev in available.values() if ev is not None and ev.note)
        points.append(f"{notes}。各来源结论不一致，{low_conf_msg}")
    elif order.defect_type in INDIRECT_DEFECT_NOTES:
        points.append(INDIRECT_DEFECT_NOTES[order.defect_type])
    elif len(available) == 1:
        only_mod = next(iter(available))
        mod_map = FAN_MODALITY_ZH if order.defect_type in FAN_DEFECT_TYPES else DEFAULT_MODALITY_ZH
        points.append(f"只有{mod_map[only_mod]}单一来源证据，需要人工补充核验。")
    elif order.confidence < CONFIDENCE_REVIEW_THRESHOLD:
        points.append(low_conf_msg)
    else:
        points.append("有单一模态报警但综合严重度偏低或需结合现场核实，建议人工复核。")

    return tuple(points)


def build_scheduled_items(
    scenario: PlanningScenario,
    tasks: tuple[MaintenanceTask, ...],
    assignments: dict[str, int | None],
) -> tuple[ScheduledItem, ...]:
    """Materialize solved assignments into shared/plan.json-compatible ScheduledItems."""
    traffic_model = TrafficDelayModel(scenario.traffic)
    names = {f.id: f.name for f in scenario.facilities}
    orders = scenario.order_map()
    rainy_nights = [
        n for n in range(scenario.horizon_nights) if scenario.rain_mm_h[n] > scenario.rain_limit_mm_h
    ]

    scheduled_tasks = [t for t in tasks if assignments.get(t.task_id) is not None]
    scheduled_tasks.sort(key=lambda t: (assignments[t.task_id], -t.severity, t.visit, t.order_id))

    result: list[ScheduledItem] = []
    for task in scheduled_tasks:
        night = assignments[task.task_id]
        assert night is not None
        work_day = scenario.work_day(night)
        delay_min = round(traffic_model.extra_delay_min(task.facility_id, work_day), 1)
        order = orders[task.order_id]

        reasons: list[str] = ["夜间低流量窗口 00:00-05:00"]
        if task.visit > 1:
            if task.from_feedback:
                note_part = f"（{task.feedback_note}）" if task.feedback_note else ""
                reasons.append(
                    f"第 {task.visit} 次续排施工{note_part}，当前剩余严重度 {task.severity:.2f}，须在第 {task.visit - 1} 次之后"
                )
            else:
                reasons.append(
                    f"第 {task.visit} 次施工，处理剩余病害（严重度 {task.severity:.2f}），须在第 {task.visit - 1} 次之后"
                )
        else:
            if task.level == "high":
                reasons.append("高风险工单须在 48 小时内处理")
            elif task.level == "medium":
                reasons.append("中风险工单安排在 7 天内")
            else:
                reasons.append("低风险工单利用空余窗口安排")

        if task.expected_residual > 0:
            reasons.append(
                f"一晚不能修完，预计降到 {task.expected_residual:.2f}，需要再施工一次"
            )

        conflicts = scenario.conflicts.get(task.facility_id, ())
        if conflicts:
            conflict_names = "、".join(names.get(fid, fid) for fid in conflicts)
            reasons.append(f"{conflict_names}当夜不封道")

        if rainy_nights and any(r < night for r in rainy_nights):
            avoided = "、".join(
                f"{scenario.work_day(r).strftime('%m-%d')}({scenario.rain_mm_h[r]:.1f}mm/h)"
                for r in rainy_nights
            )
            reasons.append(f"已避开降雨不可作业时段：{avoided}")

        co_tasks = [
            q for q in scheduled_tasks if q.task_id != task.task_id and assignments[q.task_id] == night
        ]
        if co_tasks:
            mates = "、".join(q.label for q in co_tasks)
            reasons.append(f"与 {mates} 同夜施工，满足作业队上限且无空间冲突")

        if scenario.crew_for_night(night) > scenario.default_crew:
            reasons.append(f"当夜已临时增配至 {scenario.crew_for_night(night)} 个作业队")

        review_pts = build_review_points(order) if task.visit == 1 else ()
        result.append(
            ScheduledItem(
                order_id=task.order_id,
                visit=task.visit,
                start=f"{work_day.isoformat()}T{DEFAULT_WORK_START:%H:%M}",
                end=f"{work_day.isoformat()}T{DEFAULT_WORK_END:%H:%M}",
                lanes_closed=scenario.traffic.lanes_closed,
                est_delay_min=delay_min,
                reasons=tuple(reasons),
                review_points=review_pts,
            )
        )

    return tuple(result)


def compute_plan_diff(
    scenario: PlanningScenario,
    tasks: tuple[MaintenanceTask, ...],
    old_assignments: dict[str, int | None],
    new_assignments: dict[str, int | None],
    trigger_description: str = "",
    direct_order_ids: set[str] | None = None,
    direct_facilities: set[str] | None = None,
) -> PlanDiff:
    """Compute structured before/after task diff and causal Chinese summary."""
    names = {f.id: f.name for f in scenario.facilities}
    orders = scenario.order_map()
    task_map = {t.task_id: t for t in tasks}

    all_tids = list(dict.fromkeys(list(old_assignments.keys()) + list(new_assignments.keys())))
    changes: list[PlanChange] = []
    moved = added = removed = 0

    for tid in all_tids:
        old_n = old_assignments.get(tid)
        new_n = new_assignments.get(tid)
        if old_n == new_n:
            continue

        task = task_map.get(tid)
        if task is not None:
            oid, visit, fid = task.order_id, task.visit, task.facility_id
        else:
            parts = tid.rsplit("-", 1)
            oid = parts[0]
            visit = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 1
            fid = orders[oid].facility_id if oid in orders else ""

        fname = names.get(fid, fid)
        old_date = format_night_label(scenario, old_n) if old_n is not None else None
        new_date = format_night_label(scenario, new_n) if new_n is not None else None

        is_direct = (direct_order_ids and oid in direct_order_ids) or (
            direct_facilities and fid in direct_facilities and old_n is not None
        )

        if old_n is None and new_n is not None:
            ctype = "added"
            added += 1
            reason = (
                "因新感知数据或施工反馈新增施工次序"
                if (task and (task.from_feedback or is_direct))
                else "利用调整后空出的可行窗口排入"
            )
        elif old_n is not None and new_n is None:
            ctype = "removed"
            removed += 1
            reason = "因约束收紧或高优先级工单占用窗口，本周暂不排入"
        else:
            ctype = "moved"
            moved += 1
            if is_direct:
                reason = "直接受新增约束或工单更新影响，改期至可行窗口"
            else:
                reason = "联动调整，以避开相邻设施同夜封道并满足作业队上限"

        changes.append(
            PlanChange(
                task_id=tid,
                order_id=oid,
                visit=visit,
                facility_id=fid,
                facility_name=fname,
                change_type=ctype,
                old_night=old_n,
                new_night=new_n,
                old_date=old_date,
                new_date=new_date,
                reason=reason,
            )
        )

    changes.sort(
        key=lambda c: (
            0 if c.change_type == "moved" else (1 if c.change_type == "added" else 2),
            c.new_night if c.new_night is not None else 99,
            c.order_id,
            c.visit,
        )
    )

    total_changes = len(changes)
    prefix = f"{trigger_description}，" if trigger_description else ""
    if total_changes == 0:
        summary = f"{prefix}原排班方案已满足全部约束，无需调整作业。"
    else:
        detail_parts = []
        if moved:
            detail_parts.append(f"调整时间 {moved} 项")
        if added:
            detail_parts.append(f"新增排入 {added} 项")
        if removed:
            detail_parts.append(f"移出本周 {removed} 项")
        summary = f"{prefix}已完成重新排班，共变动 {total_changes} 项作业（{'，'.join(detail_parts)}）。"

    return PlanDiff(
        changes=tuple(changes),
        moved_count=moved,
        added_count=added,
        removed_count=removed,
        summary=summary,
    )


def explain_work_order(
    order_id: str,
    scenario: PlanningScenario,
    plan_items: tuple[ScheduledItem, ...],
    facility_ranking: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Produce a comprehensive explanation for a single work order (evidence + schedule + review)."""
    orders = scenario.order_map()
    if order_id not in orders:
        raise KeyError(f"Unknown work order '{order_id}'")

    order = orders[order_id]
    fac = scenario.facility_map()[order.facility_id]
    scheduled = [item for item in plan_items if item.order_id == order_id]
    review_pts = build_review_points(order)

    ev_details = []
    mod_map = FAN_MODALITY_ZH if order.defect_type in FAN_DEFECT_TYPES else DEFAULT_MODALITY_ZH
    for m in MODALITIES:
        ev = order.evidence.get(m)
        if ev is not None:
            ev_details.append(
                {
                    "modality": m,
                    "modality_zh": mod_map[m],
                    "score": ev.score,
                    "note": ev.note,
                    "figure": ev.figure,
                }
            )

    ranking_context = None
    if facility_ranking:
        for entry in facility_ranking:
            if entry.get("facility_id") == order.facility_id:
                for pos, r in enumerate(entry.get("ranking", []), start=1):
                    if r.get("order_id") == order_id:
                        ranking_context = {
                            "rank_in_facility": pos,
                            "total_in_facility": len(entry.get("ranking", [])),
                            "main_source": r.get("main_source"),
                            "severity_percentile": r.get("severity_percentile"),
                        }
                        break

    if scheduled:
        visit_summaries = [
            f"第 {it.visit} 次：{it.start} ~ {it.end}（预估延误 {it.est_delay_min:.1f} 分钟）"
            for it in scheduled
        ]
        schedule_text = "；".join(visit_summaries)
    else:
        schedule_text = "本周暂未排入（低风险工单，优先保障中高风险及续排作业）"

    summary_lines = [
        f"工单 {order.order_id} 位于{fac.name}（{fac.id}），病害类型：{DEFECT_ZH.get(order.defect_type, order.defect_type)}。",
        f"融合严重度 {order.severity:.2f}（{order.level}），置信度 {order.confidence:.2f}，需人工复核：{'是' if order.need_review else '否'}。",
        f"排班结果：{schedule_text}。",
    ]
    if review_pts:
        summary_lines.append(f"复核要点：{' '.join(review_pts)}")

    return {
        "order_id": order.order_id,
        "facility_id": fac.id,
        "facility_name": fac.name,
        "defect_type": order.defect_type,
        "defect_zh": DEFECT_ZH.get(order.defect_type, order.defect_type),
        "severity": order.severity,
        "level": order.level,
        "confidence": order.confidence,
        "need_review": order.need_review,
        "review_points": list(review_pts),
        "evidence": ev_details,
        "ranking_context": ranking_context,
        "scheduled_visits": [it.to_dict() for it in scheduled],
        "narrative": "\n".join(summary_lines),
    }


def list_review_items(
    scenario: PlanningScenario,
    plan_items: tuple[ScheduledItem, ...],
    facility_ranking: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """List and prioritize all work orders requiring human review."""
    fac_map = scenario.facility_map()
    first_visit_by_order: dict[str, ScheduledItem] = {}
    for item in plan_items:
        if item.visit == 1:
            first_visit_by_order[item.order_id] = item

    # Identify orders involved in tentative intra-facility comparisons
    tentative_notes: dict[str, list[str]] = {}
    for fac_entry in facility_ranking or []:
        for cmp_item in fac_entry.get("comparisons", []):
            if cmp_item.get("verdict") == "tentative":
                for key in ("more_severe", "less_severe"):
                    oid = cmp_item.get(key)
                    if oid:
                        tentative_notes.setdefault(oid, []).extend(cmp_item.get("reasons", []))

    items: list[dict[str, Any]] = []
    for order in scenario.work_orders:
        if not order.need_review:
            continue
        fac = fac_map[order.facility_id]
        pts = list(build_review_points(order))
        scheduled = first_visit_by_order.get(order.order_id)

        # Priority score: high severity + low confidence contradiction + soonest scheduled visit
        urgency_bonus = 2.0 if order.level == "high" else (1.0 if order.level == "medium" else 0.0)
        contradiction_bonus = 1.0 if order.confidence < CONFIDENCE_REVIEW_THRESHOLD else 0.0
        priority_score = round(order.severity * 2.0 + urgency_bonus + contradiction_bonus, 3)

        items.append(
            {
                "order_id": order.order_id,
                "facility_id": fac.id,
                "facility_name": fac.name,
                "defect_type": order.defect_type,
                "defect_zh": DEFECT_ZH.get(order.defect_type, order.defect_type),
                "severity": order.severity,
                "level": order.level,
                "confidence": order.confidence,
                "available_modalities": order.available_modalities,
                "review_points": pts,
                "ranking_notes": list(dict.fromkeys(tentative_notes.get(order.order_id, []))),
                "first_scheduled_start": scheduled.start if scheduled else None,
                "priority_score": priority_score,
            }
        )

    items.sort(key=lambda x: (-x["priority_score"], x["confidence"], x["order_id"]))
    for rank, item in enumerate(items, start=1):
        item["review_priority_rank"] = rank
    return items
