"""Exact Branch-and-Bound constraint optimization solver for multi-visit scheduling.

Key capabilities:
- Multi-stage visits (1, 2, 3+ visits) driven by severity decay (STEP = 0.50) and
  real-time construction feedback (residual severity after a visit).
- Heterogeneous per-night crew capacities (`crew_for_night(n)`).
- Facility-night operational blocks, rainfall limits, spatial conflict graph, and
  optional same-facility concurrency control.
- Admissible Lagrangian dual lower bound over per-night crew capacities.
- Exact conflict-signature + active-precedence state dominance memoization.
- Replanning stability penalty (`change_penalty`) when `old_assignments` is given.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

from decision.models import (
    HIGH_RISK_DUE_NIGHT_INDEX,
    HIGH_SEVERITY_THRESHOLD,
    SEVERITY_REDUCTION_PER_VISIT,
    ConstructionFeedback,
    MaintenanceTask,
    PlanningScenario,
    round_half_up,
)
from decision.traffic import TrafficDelayModel


@dataclass(frozen=True)
class SolveOutcome:
    """Raw output of the exact optimization solver."""

    tasks: tuple[MaintenanceTask, ...]
    assignments: dict[str, int | None]
    total_cost: float
    overdue_tasks: tuple[MaintenanceTask, ...]
    nodes_explored: int
    pruned_by_bound: int
    pruned_by_memo: int

    @property
    def feasible(self) -> bool:
        return len(self.overdue_tasks) == 0


def task_id_for(order_id: str, visit: int) -> str:
    return order_id if visit == 1 else f"{order_id}-{visit}"


def expand_tasks(scenario: PlanningScenario) -> list[MaintenanceTask]:
    """Expand work orders and construction feedback into ordered MaintenanceTasks.

    Rules:
    - Each work order starts with visit 1 at `order.severity`.
    - Normally, one night reduces severity by at most `SEVERITY_REDUCTION_PER_VISIT` (0.50).
      If severity >= HIGH_SEVERITY_THRESHOLD (0.70), expected residual is `severity - 0.50`
      and a follow-up visit is automatically spawned.
    - If `ConstructionFeedback` is recorded for `(order_id, visit)`:
      * The reported visit is pinned to `completed_night` (if provided).
      * Actual residual severity overrides the default decay estimate.
      * If residual severity > 0 (for an already multi-visit / non-trivial defect,
        specifically `residual_severity >= 0.05`), a next visit is spawned!
      * If residual severity is still high (`>= 0.70`), the follow-up visit inherits
        high-risk urgency (`due_night = min(horizon - 1, completed_night + 2)` when
        `completed_night` is known) and spawns a subsequent visit (e.g., 3rd visit).
    """
    feedback_by_key: dict[tuple[str, int], ConstructionFeedback] = {
        (fb.order_id, fb.visit): fb for fb in scenario.feedbacks
    }
    tasks: list[MaintenanceTask] = []

    for order in scenario.work_orders:
        visit = 1
        cur_severity = order.severity
        prev_task_id: str | None = None
        from_feedback = False
        fb_note = ""
        due_night: int | None = (
            HIGH_RISK_DUE_NIGHT_INDEX if cur_severity >= HIGH_SEVERITY_THRESHOLD else None
        )
        min_night = 0

        while visit <= scenario.horizon_nights:
            tid = task_id_for(order.order_id, visit)
            fb = feedback_by_key.get((order.order_id, visit))

            if fb is not None:
                expected_residual = round_half_up(max(0.0, fb.residual_severity), 2)
                pinned = fb.completed_night
            else:
                expected_residual = (
                    round_half_up(cur_severity - SEVERITY_REDUCTION_PER_VISIT, 2)
                    if cur_severity >= HIGH_SEVERITY_THRESHOLD
                    else 0.0
                )
                pinned = None

            tasks.append(
                MaintenanceTask(
                    task_id=tid,
                    order_id=order.order_id,
                    facility_id=order.facility_id,
                    visit=visit,
                    severity=cur_severity,
                    after_task_id=prev_task_id,
                    expected_residual=expected_residual,
                    due_night=due_night,
                    min_night=min_night,
                    pinned_night=pinned,
                    from_feedback=from_feedback,
                    feedback_note=fb_note,
                )
            )

            # Determine if another visit is needed
            if expected_residual <= 0.0:
                break
            if fb is None and cur_severity < HIGH_SEVERITY_THRESHOLD:
                break

            prev_task_id = tid
            cur_severity = expected_residual
            from_feedback = fb is not None
            fb_note = fb.note if fb is not None else ""
            if fb is not None and fb.completed_night is not None:
                min_night = fb.completed_night + 1
                if cur_severity >= HIGH_SEVERITY_THRESHOLD:
                    due_night = min(scenario.horizon_nights - 1, fb.completed_night + 2)
                else:
                    due_night = None
            else:
                min_night = visit  # strictly after visit-1
                due_night = None
            visit += 1

    return tasks


def task_cost(
    scenario: PlanningScenario,
    traffic_model: TrafficDelayModel,
    task: MaintenanceTask,
    night: int | None,
    old_assignments: dict[str, int | None] | None = None,
) -> float:
    """Evaluate single-task objective contribution for placing `task` on `night` (or skipping)."""
    w = scenario.weights
    if night is None:
        if task.level == "high":
            return w.skip_high_penalty
        if task.level == "medium" or task.after_task_id is not None:
            return w.skip_medium_penalty
        return w.skip_low_penalty

    delay = traffic_model.extra_delay_min(task.facility_id, scenario.work_day(night))
    is_high = task.level == "high"
    within_due = task.due_night is not None and night <= task.due_night

    # High-risk visits scheduled within their 48h due window incur no wait penalty
    wait_term = 0.0 if (is_high and within_due) else w.wait_weight * task.severity * night
    cost = w.delay_weight * delay + wait_term

    if task.due_night is not None and night > task.due_night:
        cost += w.late_penalty * (night - task.due_night) * (0.5 + task.severity)

    if old_assignments and task.task_id in old_assignments:
        if old_assignments[task.task_id] != night and task.pinned_night is None:
            cost += w.change_penalty

    return cost


def _topological_branch_order(tasks: list[MaintenanceTask]) -> list[MaintenanceTask]:
    """Order tasks respecting precedence (`after_task_id`) while branching on highest urgency first."""
    by_id = {t.task_id: t for t in tasks}
    children: dict[str, list[str]] = {t.task_id: [] for t in tasks}
    indegree: dict[str, int] = {t.task_id: 0 for t in tasks}
    for t in tasks:
        if t.after_task_id is not None and t.after_task_id in by_id:
            children[t.after_task_id].append(t.task_id)
            indegree[t.task_id] += 1

    # Min-heap key: pinned first, higher severity first, earlier visit first, deterministic order_id
    def priority(t: MaintenanceTask) -> tuple[int, float, int, str]:
        return (0 if t.pinned_night is not None else 1, -t.severity, t.visit, t.task_id)

    heap: list[tuple[tuple[int, float, int, str], str]] = [
        (priority(t), t.task_id) for t in tasks if indegree[t.task_id] == 0
    ]
    heapq.heapify(heap)

    ordered: list[MaintenanceTask] = []
    while heap:
        _, tid = heapq.heappop(heap)
        ordered.append(by_id[tid])
        for child_id in children[tid]:
            indegree[child_id] -= 1
            if indegree[child_id] == 0:
                heapq.heappush(heap, (priority(by_id[child_id]), child_id))
    return ordered


def _lagrangian_dual_prices(
    options: list[list[tuple[int | None, float]]],
    capacities: list[int],
    iterations: int = 300,
) -> tuple[list[float], float]:
    """Compute non-negative night dual prices via subgradient ascent.

    For any prices lambda_n >= 0:
        L(lambda) = sum_i min_{(n,c) in opt_i} (c + lambda_n) - sum_n lambda_n * cap_n
    is a guaranteed lower bound on the true constrained optimum.
    """
    num_nights = len(capacities)
    prices = [0.0] * num_nights
    best_prices = [0.0] * num_nights
    best_bound = -math.inf
    step = 400.0

    for _ in range(iterations):
        usage = [0] * num_nights
        dual_val = -sum(p * cap for p, cap in zip(prices, capacities))
        for opt_list in options:
            best_c = math.inf
            best_n: int | None = None
            for n, c in opt_list:
                priced = c if n is None else c + prices[n]
                if priced < best_c:
                    best_c = priced
                    best_n = n
            dual_val += best_c
            if best_n is not None:
                usage[best_n] += 1

        if dual_val > best_bound:
            best_bound = dual_val
            best_prices = list(prices)

        if all(u <= cap for u, cap in zip(usage, capacities)):
            # Dual subgradient indicates no capacity violation; still let step decay cleanly
            if all(p == 0.0 or u == cap for p, u, cap in zip(prices, usage, capacities)):
                break

        prices = [
            max(0.0, p + step * (u - cap))
            for p, u, cap in zip(prices, usage, capacities)
        ]
        step *= 0.96

    return best_prices, best_bound


def find_overdue_tasks(
    scenario: PlanningScenario,
    tasks: list[MaintenanceTask] | tuple[MaintenanceTask, ...],
    assignments: dict[str, int | None],
) -> list[MaintenanceTask]:
    """Identify tasks violating mandatory scheduling or deadline rules."""
    overdue: list[MaintenanceTask] = []
    for task in tasks:
        assigned = assignments.get(task.task_id)
        if assigned is None:
            if task.required:
                overdue.append(task)
        elif task.due_night is not None and assigned > task.due_night:
            overdue.append(task)
        elif task.after_task_id is not None:
            prev = assignments.get(task.after_task_id)
            if prev is None or assigned <= prev:
                overdue.append(task)
    return overdue


def solve_scenario(
    scenario: PlanningScenario,
    old_assignments: dict[str, int | None] | None = None,
) -> SolveOutcome:
    """Find the globally optimal maintenance schedule via exact Branch-and-Bound."""
    traffic_model = TrafficDelayModel(scenario.traffic)
    raw_tasks = expand_tasks(scenario)
    ordered_tasks = _topological_branch_order(raw_tasks)
    num_tasks = len(ordered_tasks)
    num_nights = scenario.horizon_nights
    capacities = [scenario.crew_for_night(n) for n in range(num_nights)]

    # Build candidate (night, cost) lists sorted by ascending cost for strong first incumbents
    options: list[list[tuple[int | None, float]]] = []
    for task in ordered_tasks:
        if task.pinned_night is not None:
            pn = task.pinned_night
            if 0 <= pn < num_nights:
                c = task_cost(scenario, traffic_model, task, pn, old_assignments)
                options.append([(pn, c)])
            else:
                options.append([(None, task_cost(scenario, traffic_model, task, None, old_assignments))])
            continue

        cands: list[tuple[int | None, float]] = []
        for n in range(task.min_night, num_nights):
            if scenario.is_night_open(task.facility_id, n):
                cands.append((n, task_cost(scenario, traffic_model, task, n, old_assignments)))
        cands.append((None, task_cost(scenario, traffic_model, task, None, old_assignments)))
        cands.sort(key=lambda item: item[1])
        options.append(cands)

    prices, _ = _lagrangian_dual_prices(options, capacities)

    # Suffix minimum priced costs for O(1) lower-bound computation at each depth
    suffix_min = [0.0] * (num_tasks + 1)
    for idx in range(num_tasks - 1, -1, -1):
        suffix_min[idx] = suffix_min[idx + 1] + min(
            (c if n is None else c + prices[n]) for n, c in options[idx]
        )

    # Conflict equivalence classes for exact state memoization
    conflict_sets = {fid: set(cset) for fid, cset in scenario.conflicts.items()}
    if scenario.allow_same_facility_same_night:
        facility_sig = {fid: tuple(sorted(cset)) for fid, cset in conflict_sets.items()}
    else:
        facility_sig = {fid: (fid,) + tuple(sorted(cset)) for fid, cset in conflict_sets.items()}

    # Precompute which earlier task assignments are still awaited by suffix tasks
    active_waits: list[tuple[str, ...]] = []
    for idx in range(num_tasks):
        needed = {t.after_task_id for t in ordered_tasks[idx:] if t.after_task_id is not None}
        active_waits.append(
            tuple(t.task_id for t in ordered_tasks[:idx] if t.task_id in needed)
        )

    memo: list[dict[tuple, float]] = [{} for _ in range(num_tasks)]
    nights_facs: list[list[str]] = [[] for _ in range(num_nights)]
    current: dict[str, int | None] = {}

    best_cost = math.inf
    best_assign: dict[str, int | None] | None = None
    nodes_explored = 0
    pruned_by_bound = 0
    pruned_by_memo = 0
    eps = 1e-9

    initial_free_budget = sum(p * cap for p, cap in zip(prices, capacities))

    def dfs(depth: int, acc_cost: float, free_budget: float) -> None:
        nonlocal best_cost, best_assign, nodes_explored, pruned_by_bound, pruned_by_memo
        nodes_explored += 1

        if acc_cost + suffix_min[depth] - free_budget >= best_cost - eps:
            pruned_by_bound += 1
            return

        if depth == num_tasks:
            if acc_cost < best_cost - eps:
                best_cost = acc_cost
                best_assign = dict(current)
            return

        # State key captures exact remaining capacity, conflict footprint, and active predecessors
        night_state = tuple(
            None
            if len(nights_facs[n]) >= capacities[n]
            else (capacities[n] - len(nights_facs[n]), frozenset(facility_sig[f] for f in nights_facs[n]))
            for n in range(num_nights)
        )
        wait_state = tuple(current[pid] for pid in active_waits[depth])
        state_key = (night_state, wait_state)

        prev_best = memo[depth].get(state_key)
        if prev_best is not None and prev_best <= acc_cost + eps:
            pruned_by_memo += 1
            return
        memo[depth][state_key] = acc_cost

        task = ordered_tasks[depth]
        fac = task.facility_id
        fac_conflicts = conflict_sets.get(fac, set())
        prev_night = current[task.after_task_id] if task.after_task_id is not None else None

        for night, edge_cost in options[depth]:
            if night is None:
                current[task.task_id] = None
                dfs(depth + 1, acc_cost + edge_cost, free_budget)
                continue

            if task.after_task_id is not None:
                if prev_night is None or night <= prev_night:
                    continue

            used = nights_facs[night]
            if len(used) >= capacities[night]:
                continue

            if not scenario.allow_same_facility_same_night and fac in used:
                continue

            if any(other in fac_conflicts for other in used):
                continue

            current[task.task_id] = night
            used.append(fac)
            dfs(depth + 1, acc_cost + edge_cost, free_budget - prices[night])
            used.pop()

    dfs(0, 0.0, initial_free_budget)

    if best_assign is None:
        best_assign = {t.task_id: None for t in raw_tasks}
        best_cost = sum(
            task_cost(scenario, traffic_model, t, None, old_assignments) for t in raw_tasks
        )

    final_assignments = {t.task_id: best_assign[t.task_id] for t in raw_tasks}
    overdue = tuple(find_overdue_tasks(scenario, raw_tasks, final_assignments))

    return SolveOutcome(
        tasks=tuple(raw_tasks),
        assignments=final_assignments,
        total_cost=round(best_cost, 4),
        overdue_tasks=overdue,
        nodes_explored=nodes_explored,
        pruned_by_bound=pruned_by_bound,
        pruned_by_memo=pruned_by_memo,
    )
