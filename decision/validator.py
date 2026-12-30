"""Independent, solver-free hard-rule validator for maintenance plans."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from decision.models import (
    DEFAULT_WORK_END,
    DEFAULT_WORK_START,
    PlanningScenario,
    ScheduledItem,
    ValidationReport,
)
from decision.solver import expand_tasks


def validate_plan(
    plan: list[ScheduledItem] | tuple[ScheduledItem, ...] | list[dict[str, Any]],
    scenario: PlanningScenario,
) -> ValidationReport:
    """Validate every record in `plan` independently of the solver.

    Checks:
      1. Valid order_id, non-duplicate (order_id, visit), valid fields (reasons, delay >= 0, lanes >= 1).
      2. Work window strictly inside [00:00, 05:00] on the same date, within the 7-night horizon.
      3. Rainfall on scheduled night <= rain_limit_mm_h, and not in facility blocks.
      4. Per-night job count <= crew_for_night(n).
      5. No two conflicting (adjacent/detour-overlapping) facilities closed on the same night.
      6. Same-facility concurrency check when `allow_same_facility_same_night` is False.
      7. High-risk first visits within 48 hours (`n <= 1`), medium-risk within 7 days.
      8. All required multi-visit chains (including feedback-triggered 3rd+ visits) scheduled
         in strictly increasing night order (`visit 1 < visit 2 < visit 3 ...`), plus pinned nights.
    """
    items = [
        item if isinstance(item, ScheduledItem) else ScheduledItem.from_dict(item)
        for item in plan
    ]
    orders = scenario.order_map()
    names = {f.id: f.name for f in scenario.facilities}
    blocked = scenario.blocked_pairs()
    expected_tasks = expand_tasks(scenario)

    errors: list[str] = []
    warnings: list[str] = []
    visits_by_order: dict[str, dict[int, int]] = {}
    facilities_by_night: dict[int, list[tuple[str, str]]] = {}

    for rec in items:
        tag = f"{rec.order_id} 第 {rec.visit} 次"
        if rec.order_id not in orders:
            errors.append(f"{tag}：未知工单号")
            continue

        order = orders[rec.order_id]
        try:
            start_dt = datetime.fromisoformat(rec.start)
            end_dt = datetime.fromisoformat(rec.end)
        except ValueError:
            errors.append(f"{tag}：时间格式无效（应为 YYYY-MM-DDTHH:MM）")
            continue

        if not (
            start_dt < end_dt
            and start_dt.date() == end_dt.date()
            and DEFAULT_WORK_START <= start_dt.time()
            and end_dt.time() <= DEFAULT_WORK_END
        ):
            errors.append(f"{tag}：作业时段不在 00:00–05:00 内（{rec.start} ~ {rec.end}）")

        night_idx = (start_dt.date() - scenario.start_date).days - 1
        if not (0 <= night_idx < scenario.horizon_nights):
            errors.append(f"{tag}：排班日期 {start_dt.date()} 超出 7 天规划窗口")
            continue

        if scenario.rain_mm_h[night_idx] > scenario.rain_limit_mm_h:
            errors.append(
                f"{tag}：当夜小时降雨 {scenario.rain_mm_h[night_idx]:.1f} mm/h，超过上限 {scenario.rain_limit_mm_h:.1f} mm/h"
            )

        if (order.facility_id, night_idx) in blocked:
            errors.append(
                f"{tag}：{names.get(order.facility_id, order.facility_id)} 在第 {night_idx + 1} 晚（{start_dt.date()}）禁止封道"
            )

        if rec.lanes_closed < 1 or rec.lanes_closed >= scenario.traffic.lanes:
            errors.append(f"{tag}：封道车道数 {rec.lanes_closed} 不合法")
        if rec.est_delay_min < 0:
            errors.append(f"{tag}：预估延误 {rec.est_delay_min} 不能为负")
        if not rec.reasons:
            errors.append(f"{tag}：缺少排班理由 reasons")

        order_visits = visits_by_order.setdefault(rec.order_id, {})
        if rec.visit in order_visits:
            errors.append(f"{tag}：同一施工次序重复出现")
        else:
            order_visits[rec.visit] = night_idx

        facilities_by_night.setdefault(night_idx, []).append((order.facility_id, tag))

    # Per-night crew limit & spatial conflicts
    for night_idx, entries in sorted(facilities_by_night.items()):
        day_str = scenario.work_day(night_idx).isoformat()
        cap = scenario.crew_for_night(night_idx)
        if len(entries) > cap:
            errors.append(f"{day_str}：安排了 {len(entries)} 个作业，超过当夜作业队上限 {cap}")

        for i, (fa, tag_a) in enumerate(entries):
            for fb, tag_b in entries[i + 1 :]:
                if fb in scenario.conflicts.get(fa, ()):
                    errors.append(
                        f"{day_str}：{names.get(fa, fa)}（{tag_a}）与{names.get(fb, fb)}（{tag_b}）存在空间/绕行冲突，不可同夜封道"
                    )
                elif not scenario.allow_same_facility_same_night and fa == fb:
                    errors.append(
                        f"{day_str}：同一设施 {names.get(fa, fa)} 不允许同夜并发施工（{tag_a}、{tag_b}）"
                    )

    # Check all expected tasks (deadlines, multi-visit precedence, pinned nights)
    for task in expected_tasks:
        done = visits_by_order.get(task.order_id, {})
        assigned = done.get(task.visit)

        if assigned is None:
            if task.required:
                if task.visit == 1 and task.level == "high":
                    errors.append(f"{task.order_id}：高风险工单未排入 48 小时内")
                elif task.visit == 1 and task.level == "medium":
                    errors.append(f"{task.order_id}：中风险工单未排入 7 天内")
                else:
                    errors.append(f"{task.label}：必需的续排/二次施工未排入 7 天内")
            continue

        if task.pinned_night is not None and assigned != task.pinned_night:
            errors.append(
                f"{task.label}：已锁定在第 {task.pinned_night + 1} 晚，但实际排在第 {assigned + 1} 晚"
            )

        if task.due_night is not None and assigned > task.due_night:
            errors.append(
                f"{task.label}：高风险作业未在 48 小时内开始（最晚第 {task.due_night + 1} 晚，实际第 {assigned + 1} 晚）"
            )

        if task.visit > 1:
            prev_night = done.get(task.visit - 1)
            if prev_night is None or assigned <= prev_night:
                errors.append(
                    f"{task.label}：必须排在第 {task.visit - 1} 次施工之后"
                )

    # Review warnings (non-blocking)
    for rec in items:
        order = orders.get(rec.order_id)
        if order and order.need_review and rec.visit == 1 and not rec.review_points:
            warnings.append(f"{rec.order_id}：工单标记需复核，但 review_points 为空")

    return ValidationReport(
        passed=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
        checked_items=len(items),
    )
