"""How good the exact search is: simple methods, sudden changes, and an independent exact method.

Usage (from the repository root):
    python -m scheduling.evaluate                        # about 15 seconds
    python -m scheduling.evaluate --start 2026-12-24     # the week used in the final presentation

1. Simple methods: each job takes its own best night, or the jobs are placed one after another by
   order number or by severity. Tested on the current orders and with any two "facility closed to
   work on a night" limits added.
2. Sudden changes: every planned facility and night is cancelled once, and every night as a whole.
   Compares how many jobs move with and without the cost of a change.
3. Independent method: random cases solved again as an integer programme (scipy, skipped if missing).
"""

import argparse
import random
from datetime import date
from itertools import combinations

from scheduling.plan import read_case, title
from scheduling.solver import NIGHTS, STEP, Case, overdue, solve

METHODS = {"各自挑最好的一晚": None, "按工单编号依次排": lambda j: (j.order, j.visit), "按严重度依次排": lambda j: (-j.severity, j.visit)}


def fits(case: Case, plan: dict) -> bool:
    """Every hard rule is kept and no job is overdue."""
    jobs, nights = case.jobs(), {}
    for j in jobs:
        if (n := plan[j.id]) is not None:
            if not case.is_open(j, n) or (j.after and not (plan[j.after] is not None and plan[j.after] < n)):
                return False
            nights.setdefault(n, []).append(j.facility)
    return not overdue(case, plan) and all(
        len(x) <= case.crew and not any(g in case.conflicts[f] for f, g in combinations(x, 2)) for x in nights.values())


def simple(case: Case, order) -> dict:
    """One job after another, each on its cheapest night. order None: without looking at the other jobs."""
    plan, nights = {}, [[] for _ in range(NIGHTS)]
    for j in sorted(case.jobs(), key=order or (lambda j: j.visit)):
        choices = [(case.cost(j, None), None)]
        for n in range(NIGHTS):
            if not case.is_open(j, n) or (j.after and (plan[j.after] is None or plan[j.after] >= n)):
                continue
            if order and (len(nights[n]) >= case.crew or any(f in case.conflicts[j.facility] for f in nights[n])):
                continue
            choices.append((case.cost(j, n), n))
        plan[j.id] = n = min(choices, key=lambda x: x[0])[1]
        if n is not None:
            nights[n].append(j.facility)
    return plan


def integer_programme(case: Case, old: dict | None = None) -> float:
    """The lowest total cost by scipy.optimize.milp, x[j, n] = 1 when job j is done on night n (NIGHTS: left out)."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    jobs, width = case.jobs(), NIGHTS + 1
    at, size = lambda i, n: i * width + n, len(jobs) * width
    cost = np.array([case.cost(j, n if n < NIGHTS else None, old) for j in jobs for n in range(width)])
    free = np.array([n == NIGHTS or case.is_open(j, n) for j in jobs for n in range(width)], float)
    rows, low, high = [], [], []

    def add(cells, lo, hi):
        row = np.zeros(size)
        for k, v in cells:
            row[k] = v
        rows.append(row), low.append(lo), high.append(hi)

    for i in range(len(jobs)):
        add([(at(i, n), 1) for n in range(width)], 1, 1)
    for n in range(NIGHTS):
        add([(at(i, n), 1) for i in range(len(jobs))], 0, case.crew)
        for i, k in combinations(range(len(jobs)), 2):
            if jobs[k].facility in case.conflicts[jobs[i].facility]:
                add([(at(i, n), 1), (at(k, n), 1)], 0, 1)
    number = {j.id: i for i, j in enumerate(jobs)}
    for i, j in enumerate(jobs):
        if j.after:                        # on night n only when the first visit was on an earlier night
            for n in range(NIGHTS):
                add([(at(i, n), 1)] + [(at(number[j.after], m), -1) for m in range(n)], -NIGHTS, 0)
    r = milp(cost, constraints=LinearConstraint(np.array(rows), low, high), integrality=np.ones(size), bounds=Bounds(0, free),
             options={"mip_rel_gap": 0})
    return float(cost @ np.round(r.x))


def random_case(rnd: random.Random, base: Case) -> Case:
    ids = list(base.conflicts)
    orders = [{"order_id": f"W{i:03d}", "facility_id": rnd.choice(ids), "severity": round(rnd.random(), 2)} for i in range(1, rnd.randint(6, 11))]
    return base.change(orders=orders, crew=rnd.randint(1, 3), rain=[rnd.choice([0, 0, 0, 1.5, 5]) for _ in range(NIGHTS)],
                       blocks=frozenset((rnd.choice(ids), rnd.randrange(NIGHTS)) for _ in range(rnd.randint(0, 3))))


def moved(a: dict, b: dict) -> int:
    return sum(a[k] != b[k] for k in a)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=None)
    parser.add_argument("--cases", type=int, default=300, help="random cases for the independent method")
    args = parser.parse_args()
    case = read_case(args.start or date.today())
    base, jobs = solve(case), case.jobs()
    done = [j for j in jobs if base[j.id] is not None]
    print(f"当前工单：{len(case.orders)} 张，共 {len(jobs)} 项作业（一晚最多降低 {STEP}）；排入 {len(done)} 项，"
          f"平均延误 {sum(case.delay(j.facility, base[j.id]) for j in done) / len(done):.2f} 分钟，总代价 {case.total(base):.1f}")

    cells = [(f, n) for f in case.conflicts for n in range(NIGHTS)]
    limited = [case.change(blocks=frozenset(pair)) for pair in combinations(cells, 2)]
    solvable = [c for c in limited if fits(c, solve(c))]
    print(f"\n加两条“某设施某晚不能封道”：{len(limited)} 种，有解 {len(solvable)} 种")
    for name, order in METHODS.items():
        plan, good = simple(case, order), sum(fits(c, simple(c, order)) for c in solvable)
        state = "满足规则" if fits(case, plan) else f"不满足规则（{'、'.join(title(j) for j in overdue(case, plan)) or '同夜作业冲突'}）"
        print(f"  {name}：当前工单{state}；加限制后排成 {good} 种，{good / len(solvable):.0%}")
    print(f"  整体搜索：当前工单{'满足' if fits(case, base) else '不满足'}规则；加限制后排成 {len(solvable)} 种，100%")

    changes = [case.change(blocks=frozenset([x])) for x in dict.fromkeys((j.facility, base[j.id]) for j in done)]
    changes += [case.change(rain=[case.rain_limit + 1 if k == n else x for k, x in enumerate(case.rain)]) for n in sorted({base[j.id] for j in done})]
    kept, fresh = [solve(c, base) for c in changes], [solve(c) for c in changes]
    print(f"\n临时变化 {len(changes)} 种：平均移动 {sum(moved(base, p) for p in kept) / len(changes):.1f} 项，"
          f"不计改动代价时 {sum(moved(base, p) for p in fresh) / len(changes):.1f} 项")

    try:
        import scipy  # noqa: F401
    except ImportError:
        print("\n没有安装 scipy，跳过与整数规划的核对")
        return
    rnd = random.Random(0)
    cases = [random_case(rnd, case) for _ in range(args.cases)]
    same = sum(abs(c.total(solve(c)) - integer_programme(c)) < 1e-4 for c in cases)
    print(f"\n与整数规划核对：{len(cases)} 个随机案例，总代价一致 {same} 个")


if __name__ == "__main__":
    main()
