"""Command-line interface for the Huheng (沪衡) Maintenance Decision System.

Usage examples:
    python -m decision.cli plan --start 2026-12-24 --write
    python -m decision.cli check --start 2026-12-24
    python -m decision.cli replan --start 2026-12-24 --block B1:1
    python -m decision.cli explain W004 --start 2026-12-24
    python -m decision.cli reviews --start 2026-12-24
    python -m decision.cli region
    python -m decision.cli weather
    python -m decision.cli analyze --start 2026-12-24 --kind preferences
    python -m decision.cli demo
    python -m decision.cli serve --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from decision import DEFAULT_SHARED_DIR
from decision.engine import DecisionEngine
from decision.io import (
    build_scenario_from_shared,
    load_facilities,
    load_plan,
    load_weather,
    write_json,
)
from decision.models import ConstructionFeedback, FacilityBlock
from decision.validator import validate_plan
from decision.weather import fetch_open_meteo_forecast


def _parse_block(spec: str) -> FacilityBlock:
    parts = spec.split(":")
    if len(parts) < 2 or not parts[1].isdigit():
        raise argparse.ArgumentTypeError(f"Invalid block '{spec}'. Expected FACILITY:NIGHT (e.g. B1:1)")
    return FacilityBlock(
        facility_id=parts[0].strip(),
        night=int(parts[1]),
        reason=parts[2].strip() if len(parts) > 2 else "命令行指定禁封",
    )


def _parse_crew_override(spec: str) -> tuple[int, int]:
    parts = spec.split(":")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise argparse.ArgumentTypeError(f"Invalid crew override '{spec}'. Expected NIGHT:CREW (e.g. 2:3)")
    return int(parts[0]), int(parts[1])


def _print_result(result, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return

    print(f"\n=== 排班结果（起始晚：{result.start_date}）===")
    print(f"状态: {'可行 [PASS]' if result.feasible else '存在超期/冲突 [INFEASIBLE]'}")
    print(f"摘要: {result.explanation}")
    m = result.metrics
    print(
        f"指标: 已排工单 {m.scheduled_orders}/{m.total_orders} | 施工次序 {m.scheduled_visits} | "
        f"高风险48h内 {m.high_risk_within_48h}/{m.total_high_risk} | 平均延误 {m.avg_delay_min:.2f} 分钟"
    )
    print("\n排班明细:")
    for item in result.plan:
        rev = " [待复核]" if item.review_points else ""
        print(
            f"  {item.start} ~ {item.end[-5:]}  {item.order_id} 第 {item.visit} 次  "
            f"封道 {item.lanes_closed} 车道  延误 {item.est_delay_min:.1f} min{rev}"
        )
    if result.diff and result.diff.changes:
        print(f"\n变更对照（共 {len(result.diff.changes)} 项）:")
        for ch in result.diff.changes:
            print(
                f"  - {ch.order_id} 第 {ch.visit} 次（{ch.facility_name}）[{ch.change_type}]: "
                f"{ch.old_date or '未排'} -> {ch.new_date or '未排'} | {ch.reason}"
            )
    if result.recovery_options:
        print("\n自动恢复建议:")
        for idx, opt in enumerate(result.recovery_options, start=1):
            print(
                f"  {idx}. {opt.title}（平均延误 {opt.avg_delay_min:.2f} min，调整 {opt.moved_count} 项）"
            )
    if not result.validation.passed:
        print("\n规则校验错误:")
        for err in result.validation.errors:
            print(f"  ! {err}")


def cmd_plan(args: argparse.Namespace) -> int:
    engine = DecisionEngine(
        start_date=args.start or date.today(),
        shared_dir=args.shared,
        default_crew=args.crew,
        preference=args.preference,
    )
    result = engine.generate_plan(
        persist_to_shared=args.write and args.out is None,
        out_path=args.out if args.write or args.out is not None else None,
    )
    _print_result(result, as_json=args.json)
    if args.write and not result.feasible:
        print("提示：当前排班未满足全部硬约束，未覆盖写入 plan.json。", file=sys.stderr)
    return 0 if result.feasible else 1


def cmd_check(args: argparse.Namespace) -> int:
    plan_path = args.plan or (args.shared / "plan.json")
    items = load_plan(plan_path)
    start = args.start
    if start is None and items:
        earliest = min(datetime.fromisoformat(it.start).date() for it in items)
        start = earliest - timedelta(days=1)
    start = start or date.today()
    scenario, _, _ = build_scenario_from_shared(
        start, shared_dir=args.shared, default_crew=args.crew
    )
    report = validate_plan(items, scenario)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    elif report.passed:
        print(f"OK: {report.checked_items} 项作业全部通过规则校验（起始晚 {start.isoformat()}）。")
    else:
        print("校验失败：")
        for err in report.errors:
            print(f"  - {err}")
    return 0 if report.passed else 1


def cmd_replan(args: argparse.Namespace) -> int:
    engine = DecisionEngine(
        start_date=args.start or date.today(),
        shared_dir=args.shared,
        default_crew=args.crew,
        preference=args.preference,
    )
    engine.generate_plan()
    crew_ov = dict(args.crew_override or [])

    if args.feedback:
        parts = args.feedback.split(":")
        if len(parts) < 3:
            print("错误：--feedback 格式应为 ORDER_ID:VISIT:RESIDUAL[:NOTE]", file=sys.stderr)
            return 2
        fb = ConstructionFeedback(
            order_id=parts[0],
            visit=int(parts[1]),
            residual_severity=float(parts[2]),
            note=parts[3] if len(parts) > 3 else "",
        )
        result = engine.replan_with_feedback(
            fb,
            auto_recover=args.auto_recover,
            crew_overrides=crew_ov,
            persist_to_shared=args.write,
        )
    else:
        result = engine.replan_with_constraints(
            add_blocks=args.block or [],
            crew_overrides=crew_ov,
            persist_to_shared=args.write,
        )
    _print_result(result, as_json=args.json)
    return 0 if result.feasible else 1


def cmd_explain(args: argparse.Namespace) -> int:
    engine = DecisionEngine(
        start_date=args.start or date.today(),
        shared_dir=args.shared,
        default_crew=args.crew,
    )
    info = engine.explain_order(args.order_id)
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print(info["narrative"])
        print("\n多源证据:")
        for ev in info["evidence"]:
            print(f"  - {ev['modality_zh']} ({ev['score']:.2f}): {ev['note']}")
    return 0


def cmd_reviews(args: argparse.Namespace) -> int:
    engine = DecisionEngine(
        start_date=args.start or date.today(),
        shared_dir=args.shared,
        default_crew=args.crew,
    )
    reviews = engine.get_reviews()
    if args.json:
        print(json.dumps(reviews, ensure_ascii=False, indent=2))
    else:
        print(f"需人工复核工单（共 {len(reviews)} 项，按优先级排序）：")
        for r in reviews:
            print(
                f"  #{r['review_priority_rank']} {r['order_id']} ({r['facility_name']}·{r['defect_zh']}) "
                f"严重度={r['severity']:.2f} 置信度={r['confidence']:.2f} 首次排班={r['first_scheduled_start'] or '未排'}"
            )
            for pt in r["review_points"]:
                print(f"     理由: {pt}")
    return 0


def cmd_region(args: argparse.Namespace) -> int:
    engine = DecisionEngine(shared_dir=args.shared)
    report = engine.get_spatial_report()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("=== 空间路网绕行与冲突分析 ===")
        for fid, d in report["detours"].items():
            if d:
                print(f"  {fid}: 绕行总长 {d['detour_km']:.1f} km（多走 {d['extra_km']:.1f} km），途经 {'、'.join(d['roads'])}")
        print("\n设施两两关系:")
        for p in report["pairs"]:
            tag = "不可同夜" if p["conflict"] else "可以同夜"
            print(f"  {p['facility_a']} - {p['facility_b']} [{tag}]: {p['explanation']}")

    if args.write:
        facilities = load_facilities(args.shared)
        updated = []
        for f in facilities:
            d = f.to_dict()
            d["neighbors"] = report["conflicts"][f.id]
            updated.append(d)
        write_json(args.shared / "facilities.json", updated)
        print(f"\n已同步更新 {args.shared / 'facilities.json'}")
    return 0


def cmd_weather(args: argparse.Namespace) -> int:
    weather_path = args.shared / "weather.json"
    weather = load_weather(args.shared)
    data = weather.to_dict()

    if args.clear:
        data["forecast"] = None
        write_json(weather_path, data)
        print("已清除实时预报，恢复为情景降雨数据。")
        return 0

    if args.fetch:
        forecast = fetch_open_meteo_forecast()
        data["forecast"] = forecast
        write_json(weather_path, data)
        print(f"已从 Open-Meteo 更新 {len(forecast['nights'])} 晚降雨预报至 {weather_path}")
        return 0

    engine = DecisionEngine(start_date=args.start or date.today(), shared_dir=args.shared)
    print(f"降雨来源: {engine.rain_source}（阈值: > {engine.scenario.rain_limit_mm_h:.1f} mm/h 不可作业）")
    for n, mm_h in enumerate(engine.scenario.rain_mm_h):
        day = engine.scenario.work_day(n).isoformat()
        status = "不可作业" if mm_h > engine.scenario.rain_limit_mm_h else "可作业"
        print(f"  第 {n + 1} 晚（作业日 {day}）: {mm_h:.1f} mm/h  [{status}]")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    engine = DecisionEngine(
        start_date=args.start or date.today(),
        shared_dir=args.shared,
        default_crew=args.crew,
    )
    if args.kind == "postponement":
        out = engine.analyze_postponement()
    elif args.kind == "contingencies":
        out = engine.analyze_contingencies()
    else:
        out = engine.compare_preferences()
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Run the complete Huheng Poster (2026-12-24) 4-step interactive decision walkthrough."""
    start = date(2026, 12, 24)
    print("=" * 68)
    print("《沪衡》跨设施养护窗口协同决策系统 —— Poster 全流程演示（2026-12-24）")
    print("=" * 68)

    engine = DecisionEngine(start_date=start, shared_dir=args.shared, default_crew=2)
    r0 = engine.generate_plan()
    print("\n[阶段 0] 初始 7 晚最优排班")
    _print_result(r0)

    print("\n" + "-" * 68)
    print("[阶段 1] 一句话加约束重排：周五晚南浦大桥 (B1) 不能封道")
    r1 = engine.replan_with_constraints(
        add_blocks=[FacilityBlock("B1", 1, "周五晚南浦大桥不能封道")]
    )
    _print_result(r1)

    print("\n" + "-" * 68)
    print("[阶段 2] 新感知数据重排：上传 W010 新照片和振动数据，严重度升至 1.00")
    engine_s2 = DecisionEngine(start_date=start, shared_dir=args.shared, default_crew=2)
    engine_s2.generate_plan()
    w010_new = engine_s2.scenario.order_map()["W010"].to_dict()
    w010_new["severity"] = 1.0
    w010_new["confidence"] = 0.92
    w010_new["evidence"]["visual"]["score"] = 0.98
    w010_new["evidence"]["vibration"]["score"] = 0.91
    r2_raw = engine_s2.replan_with_work_order_update(w010_new, auto_recover=False)
    print("  -> 默认 2 作业队检测结果:")
    _print_result(r2_raw)
    if not r2_raw.feasible and r2_raw.recovery_options:
        print("  -> 采纳首推恢复方案后:")
        r2_rec = engine_s2.apply_recovery_option(r2_raw.recovery_options[0])
        _print_result(r2_rec)

    print("\n" + "-" * 68)
    print("[阶段 3] 施工结果反馈续排：W008 首次施工后未修好（仍为高风险 0.85），续排第 3 次")
    engine_s3 = DecisionEngine(start_date=start, shared_dir=args.shared, default_crew=2)
    engine_s3.generate_plan()
    r3 = engine_s3.replan_with_feedback(
        ConstructionFeedback(
            order_id="W008",
            visit=1,
            residual_severity=0.85,
            completed_night=0,
            note="W008 没修好，还是高风险",
        ),
        auto_recover=True,
    )
    _print_result(r3)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from decision.api import run_server

    run_server(
        host=args.host,
        port=args.port,
        shared_dir=args.shared,
        start_date=args.start,
        default_crew=args.crew,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m decision.cli",
        description="沪衡跨设施养护窗口协同决策系统 CLI",
    )
    parser.add_argument("--shared", type=Path, default=DEFAULT_SHARED_DIR, help="shared/ 数据目录")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="生成 7 晚最优排班方案")
    p_plan.add_argument("--start", type=date.fromisoformat, default=None, help="起始晚 YYYY-MM-DD")
    p_plan.add_argument("--crew", type=int, default=2, help="每晚默认作业队数")
    p_plan.add_argument("--preference", default="balanced", help="决策偏好: balanced|delay_first|risk_first|stability_first")
    p_plan.add_argument("--write", action="store_true", help="将可行排班写入 shared/plan.json")
    p_plan.add_argument("--out", type=Path, default=None, help="指定输出路径")
    p_plan.add_argument("--json", action="store_true", help="输出完整 JSON")
    p_plan.set_defaults(func=cmd_plan)

    p_check = sub.add_parser("check", help="独立规则校验 plan.json")
    p_check.add_argument("--plan", type=Path, default=None, help="待校验的 plan.json 路径")
    p_check.add_argument("--start", type=date.fromisoformat, default=None)
    p_check.add_argument("--crew", type=int, default=2)
    p_check.add_argument("--json", action="store_true")
    p_check.set_defaults(func=cmd_check)

    p_replan = sub.add_parser("replan", help="动态加约束或施工反馈重排")
    p_replan.add_argument("--start", type=date.fromisoformat, default=None)
    p_replan.add_argument("--crew", type=int, default=2)
    p_replan.add_argument("--preference", default="balanced")
    p_replan.add_argument("--block", action="append", type=_parse_block, help="格式 FACILITY:NIGHT[:REASON]")
    p_replan.add_argument("--crew-override", action="append", type=_parse_crew_override, help="格式 NIGHT:CREW")
    p_replan.add_argument("--feedback", default=None, help="格式 ORDER_ID:VISIT:RESIDUAL[:NOTE]")
    p_replan.add_argument("--auto-recover", action="store_true", help="无解时自动采纳最优恢复方案")
    p_replan.add_argument("--write", action="store_true")
    p_replan.add_argument("--json", action="store_true")
    p_replan.set_defaults(func=cmd_replan)

    p_exp = sub.add_parser("explain", help="解释单条工单的多源证据与排班理由")
    p_exp.add_argument("order_id", help="工单编号，如 W004")
    p_exp.add_argument("--start", type=date.fromisoformat, default=None)
    p_exp.add_argument("--crew", type=int, default=2)
    p_exp.add_argument("--json", action="store_true")
    p_exp.set_defaults(func=cmd_explain)

    p_rev = sub.add_parser("reviews", help="列出并排序全部需人工复核项")
    p_rev.add_argument("--start", type=date.fromisoformat, default=None)
    p_rev.add_argument("--crew", type=int, default=2)
    p_rev.add_argument("--json", action="store_true")
    p_rev.set_defaults(func=cmd_reviews)

    p_reg = sub.add_parser("region", help="OSM 路网绕行与空间冲突分析")
    p_reg.add_argument("--write", action="store_true", help="同步更新 facilities.json 的 neighbors")
    p_reg.add_argument("--json", action="store_true")
    p_reg.set_defaults(func=cmd_region)

    p_w = sub.add_parser("weather", help="查看或拉取 Open-Meteo 降雨预报")
    p_w.add_argument("--start", type=date.fromisoformat, default=None)
    p_w.add_argument("--fetch", action="store_true", help="联网更新上海 16 天预报")
    p_w.add_argument("--clear", action="store_true", help="清除预报并恢复情景降雨")
    p_w.set_defaults(func=cmd_weather)

    p_an = sub.add_parser("analyze", help="决策分析（改期代价 / 应急预案 / 偏好对比）")
    p_an.add_argument("--start", type=date.fromisoformat, default=None)
    p_an.add_argument("--crew", type=int, default=2)
    p_an.add_argument("--kind", choices=("postponement", "contingencies", "preferences"), default="preferences")
    p_an.set_defaults(func=cmd_analyze)

    p_demo = sub.add_parser("demo", help="运行 Poster 2026-12-24 完整四阶段演示")
    p_demo.set_defaults(func=cmd_demo)

    p_srv = sub.add_parser("serve", help="启动 HTTP/FastAPI 决策服务")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--start", type=date.fromisoformat, default=None)
    p_srv.add_argument("--crew", type=int, default=2)
    p_srv.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
