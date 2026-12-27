"""Write and check shared/plan.json.

Usage (from the repository root):
    python -m scheduling.plan                       # seven nights from today, written to shared/plan.json
    python -m scheduling.plan --start 2026-12-24    # first evening
    python -m scheduling.plan --crew 3              # jobs per night, 2 by default
    python -m scheduling.plan --out plan.json       # another file
    python -m scheduling.plan --check               # checks shared/plan.json against the agreed rules

Only the standard library is needed. perception/serve.py calls current() for each day, so the
page always gets a schedule that starts tonight.
"""

import argparse
import json
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path

from scheduling import SHARED_DIR
from scheduling.region import Region
from scheduling.solver import DUE, NIGHTS, SERIOUS, Case, Job, level, overdue, solve

WINDOW = time(0, 0), time(5, 0)
MODALITIES = ("visual", "audio", "vibration")
INDIRECT = {"spalling": "裂缝模型不能确认剥落，需要核对现场记录。", "pothole": "裂缝模型不能确认坑槽，需要核对路面记录。",
            "joint_damage": "裂缝模型不能确认伸缩缝损伤，需要检查接缝。", "water_leakage": "目前没有渗水专用检测，需要现场检查渗水和排水设备。"}
SOURCE = {"visual": "图像", "audio": "敲击回波", "vibration": "振动"}
FAN_SOURCE = {"visual": "图像", "audio": "声音", "vibration": "轴承振动"}
FAN_DEFECTS = ("equipment_noise", "water_leakage")


def load(name: str, folder: Path = SHARED_DIR):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def night_rain(weather: dict, start: date) -> list[float]:
    """The forecast when it covers all seven nights, otherwise the scenario."""
    nights = (weather.get("forecast") or {}).get("nights", {})
    days = [(start + timedelta(days=n + 1)).isoformat() for n in range(NIGHTS)]
    return [nights[d] for d in days] if all(d in nights for d in days) else list(weather["scenario_mm_h"])


def read_case(start: date, folder: Path = SHARED_DIR, **fields) -> Case:
    facilities, weather = load("facilities.json", folder), load("weather.json", folder)
    ids = [f["id"] for f in facilities]
    conflicts = (Region(load("region_map.json", folder), ids).conflicts() if (folder / "region_map.json").exists()
                 else {f["id"]: f["neighbors"] for f in facilities})
    return Case(load("work_orders.json", folder), conflicts, load("traffic.json", folder), start,
                night_rain(weather, start), weather["limit_mm_h"], **fields)


def review_point(o: dict) -> list[str]:
    """Why an order needs a review. The rules are in 数据接口对齐说明.md."""
    if not o["need_review"]:
        return []
    evidence = {m: o["evidence"][m] for m in MODALITIES if o["evidence"][m]}
    score, low = [e["score"] for e in evidence.values()], f"置信度只有 {o['confidence']:.2f}，低于 0.60。"
    if o["confidence"] < 0.6 and max(score) - min(score) >= 0.5:
        return [f"{'；'.join(e['note'] for e in evidence.values())}。各来源结论不一致，{low}"]
    if o["defect_type"] in INDIRECT:
        return [INDIRECT[o["defect_type"]]]
    if len(evidence) == 1:
        return [f"只有{(FAN_SOURCE if o['defect_type'] in FAN_DEFECTS else SOURCE)[next(iter(evidence))]}一个来源，需要补充证据。"]
    return [low if o["confidence"] < 0.6 else "有来源报警，但严重度不高，需要核查。"]


def title(j: Job) -> str:
    return j.order if j.visit == 1 else f"{j.order} 第 {j.visit} 次"


def records(case: Case, plan: dict, names: dict[str, str]) -> list[dict]:
    """The schedule with the fields of plan.json."""
    jobs, orders, out = case.jobs(), {o["order_id"]: o for o in case.orders}, []
    for j in sorted((j for j in jobs if plan[j.id] is not None), key=lambda j: (plan[j.id], -j.severity)):
        n, day = plan[j.id], case.day(plan[j.id]).isoformat()
        reasons = ["夜间低流量窗口 00:00-05:00",
                   f"第 {j.visit} 次施工，处理剩余病害（严重度 {j.severity:.2f}），须在第 {j.visit - 1} 次之后" if j.visit > 1 else
                   {"high": "高风险工单须在 48 小时内处理", "medium": "中风险工单安排在 7 天内", "low": "低风险工单使用空余窗口"}[j.level]]
        if j.left:
            reasons.append(f"一晚不能修完，预计降到 {j.left:.2f}，需要再施工一次")
        if case.conflicts[j.facility]:
            reasons.append(f"{'、'.join(names[f] for f in case.conflicts[j.facility])}当夜不封道")
        if mates := "、".join(title(q) for q in jobs if q.id != j.id and plan[q.id] == n):
            reasons.append(f"与 {mates}{'' if mates.endswith('次') else ' '}同夜，不冲突")
        out.append({"order_id": j.order, "visit": j.visit, "start": f"{day}T{WINDOW[0]:%H:%M}", "end": f"{day}T{WINDOW[1]:%H:%M}",
                    "lanes_closed": case.traffic["lanes_closed"], "est_delay_min": round(case.delay(j.facility, n), 1),
                    "reasons": reasons, "review_points": review_point(orders[j.order]) if j.visit == 1 else []})
    return out


def current(start: date, folder: Path = SHARED_DIR, **fields) -> tuple[list[dict], list[str]]:
    """The records of the best schedule and the jobs that cannot meet their limit."""
    case = read_case(start, folder, **fields)
    plan = solve(case)
    return records(case, plan, {f["id"]: f["name"] for f in load("facilities.json", folder)}), [title(j) for j in overdue(case, plan)]


def check(plan: list[dict], case: Case) -> list[str]:
    """Problems of a plan.json, tested record by record without the solver."""
    errors, orders, nights, visits = [], {o["order_id"]: o for o in case.orders}, {}, {}
    for r in plan:
        who = f"{r['order_id']} 第 {r.get('visit', 1)} 次"
        if r["order_id"] not in orders:
            errors.append(f"{who}：没有这张工单")
            continue
        start, end = (datetime.fromisoformat(r[k]) for k in ("start", "end"))
        n = (start.date() - case.start).days - 1
        if not (start < end and start.date() == end.date() and WINDOW[0] <= start.time() and end.time() <= WINDOW[1]):
            errors.append(f"{who}：不在 00:00–05:00 内")
        if not 0 <= n < NIGHTS:
            errors.append(f"{who}：不在 7 天内")
            continue
        if case.rain[n] > case.rain_limit:
            errors.append(f"{who}：当夜降雨 {case.rain[n]} mm/h，超过 {case.rain_limit} mm/h")
        if not r["reasons"] or r["est_delay_min"] < 0 or r["lanes_closed"] < 1:
            errors.append(f"{who}：理由、延误或封道车道不符合约定")
        if visits.setdefault(r["order_id"], {}).setdefault(r.get("visit", 1), n) != n:
            errors.append(f"{who}：重复出现")
        nights.setdefault(n, []).append(orders[r["order_id"]]["facility_id"])
    for n, closed in sorted(nights.items()):
        if len(closed) > case.crew:
            errors.append(f"{case.day(n)}：{len(closed)} 个作业，超过每晚 {case.crew} 个")
        for i, f in enumerate(closed):
            errors += [f"{case.day(n)}：{f} 和 {g} 不能同夜封道" for g in closed[i + 1:] if g in case.conflicts[f]]
    for i, o in orders.items():
        done, risk = visits.get(i, {}), level(o["severity"])
        if risk == "high" and done.get(1, NIGHTS) > DUE:
            errors.append(f"{i}：高风险工单没有在 48 小时内施工")
        elif risk == "medium" and 1 not in done:
            errors.append(f"{i}：中风险工单没有排入 7 天内")
        if o["severity"] >= SERIOUS and done.get(2, -1) <= done.get(1, NIGHTS):
            errors.append(f"{i}：没有第 2 次施工，或早于第 1 次")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=None, help="first evening, YYYY-MM-DD")
    parser.add_argument("--crew", type=int, default=2)
    parser.add_argument("--out", type=Path, default=SHARED_DIR / "plan.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        plan = json.loads(args.out.read_text(encoding="utf-8"))
        start = args.start or min(datetime.fromisoformat(r["start"]).date() for r in plan) - timedelta(days=1)
        errors = check(plan, read_case(start, crew=args.crew))
        print("\n".join(errors) or f"OK: {len(plan)} 项作业符合全部规则")
        return 1 if errors else 0

    start = args.start or date.today()
    plan, late = current(start, crew=args.crew)
    for r in plan:
        print(f"{r['start'][:10]}  {r['order_id']} 第 {r['visit']} 次  延误 {r['est_delay_min']:.1f} 分钟")
    if late:
        print(f"没有满足全部规则的排法，{'、'.join(late)} 不能按期完成。没有写入文件，可以用 --crew 增加每晚作业数。")
        return 1
    args.out.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
