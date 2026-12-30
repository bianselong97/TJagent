"""Comprehensive unit, optimality, Poster-scenario, and HTTP API tests for `decision`."""

from __future__ import annotations

import json
import math
import random
import threading
import unittest
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from itertools import product

from decision import DEFAULT_SHARED_DIR
from decision.api import create_stdlib_server
from decision.engine import DecisionEngine
from decision.io import (
    build_scenario_from_shared,
    load_facilities,
    load_region_analyzer,
    load_traffic,
    load_weather,
    load_work_orders,
)
from decision.models import (
    ConstructionFeedback,
    Facility,
    FacilityBlock,
    ModalityEvidence,
    PlanningScenario,
    TrafficConfig,
    WorkOrder,
)
from decision.solver import expand_tasks, solve_scenario, task_cost
from decision.traffic import TrafficDelayModel
from decision.validator import validate_plan
from decision.weather import aggregate_window_precipitation, resolve_night_rainfall


class SpatialAndTrafficTests(unittest.TestCase):
    def test_spatial_conflicts_match_facilities_json(self):
        facilities = load_facilities(DEFAULT_SHARED_DIR)
        analyzer = load_region_analyzer(facilities, DEFAULT_SHARED_DIR)
        self.assertIsNotNone(analyzer)
        assert analyzer is not None

        computed = analyzer.conflict_matrix()
        for fac in facilities:
            self.assertEqual(set(computed[fac.id]), set(fac.neighbors))

        # Non-conflicting pairs from Poster: B1-B2 and T1-E1
        self.assertFalse(analyzer.relations["B1"]["B2"].conflict)
        self.assertFalse(analyzer.relations["T1"]["E1"].conflict)
        # B1 closure detours through T1
        self.assertIn("T1", analyzer.detours["B1"].via_facilities)
        self.assertGreater(analyzer.detours["B1"].extra_km, 4.0)

    def test_bpr_delay_formula(self):
        cfg = load_traffic(DEFAULT_SHARED_DIR)
        model = TrafficDelayModel(cfg)
        # 2026-12-25 is Friday (weekday index 4, factor 1.0)
        d = date(2026, 12, 25)
        x = cfg.load["B1"] * cfg.weekday_factor[d.weekday()]
        expected = cfg.free_flow_min * cfg.alpha * ((2.0 * x) ** cfg.beta - x**cfg.beta)
        self.assertAlmostEqual(model.extra_delay_min("B1", d), expected, places=9)
        breakdown = model.delay_breakdown("B1", d)
        self.assertAlmostEqual(
            breakdown["travel_time_closed_min"] - breakdown["travel_time_open_min"],
            breakdown["extra_delay_min"],
            places=1,
        )

    def test_weather_aggregation_and_resolution(self):
        hourly = {
            "time": [
                "2026-12-25T00:00",
                "2026-12-25T01:00",
                "2026-12-25T02:00",
                "2026-12-25T03:00",
                "2026-12-25T04:00",
                "2026-12-25T05:00",
                "2026-12-25T06:00",
            ],
            "precipitation": [9.9, 0.2, 1.4, 0.5, 0.1, 0.0, 8.8],
        }
        agg = aggregate_window_precipitation(hourly)
        self.assertEqual(agg["2026-12-25"], 1.4)

        weather = load_weather(DEFAULT_SHARED_DIR)
        rain, source = resolve_night_rainfall(weather, date(2026, 12, 24))
        self.assertEqual(source, "scenario")
        self.assertEqual(len(rain), 7)
        self.assertGreater(rain[3], weather.limit_mm_h)  # Sunday night 3.2 mm/h


class ExactSolverOptimalityTests(unittest.TestCase):
    def test_branch_and_bound_matches_brute_force_on_random_cases(self):
        """Cross-check B&B exact optimality against brute-force enumeration on 20 random cases."""
        rng = random.Random(42)
        facilities = (
            Facility("F1", "tunnel", "设施1", ("F2",)),
            Facility("F2", "bridge", "设施2", ("F1", "F3")),
            Facility("F3", "elevated", "设施3", ("F2",)),
        )
        conflicts = {f.id: f.neighbors for f in facilities}
        traffic = TrafficConfig(
            free_flow_min=10.0,
            alpha=0.15,
            beta=4.0,
            lanes=2,
            lanes_closed=1,
            load={"F1": 0.45, "F2": 0.52, "F3": 0.58},
            weekday_factor=(1.0, 1.05, 1.0, 1.1, 1.02, 1.12, 1.15),
        )
        model = TrafficDelayModel(traffic)

        for case_idx in range(20):
            orders = []
            for k in range(4):
                sev = round(rng.choice([0.1, 0.5, 0.75, 0.92]), 2)
                orders.append(
                    WorkOrder(
                        order_id=f"O{k}",
                        facility_id=rng.choice(["F1", "F2", "F3"]),
                        defect_type="crack",
                        severity=sev,
                        confidence=0.9,
                        evidence={"visual": ModalityEvidence(sev, "ok"), "audio": None, "vibration": None},
                        need_review=False,
                    )
                )
            rain = tuple(rng.choice([0.0, 0.0, 0.5, 3.0]) for _ in range(4))
            crew_ov = {rng.randrange(4): rng.choice([1, 2, 3])}
            scenario = PlanningScenario(
                start_date=date(2026, 12, 24),
                facilities=facilities,
                work_orders=tuple(orders),
                conflicts=conflicts,
                traffic=traffic,
                rain_mm_h=rain,
                rain_limit_mm_h=2.0,
                horizon_nights=4,
                default_crew=2,
                crew_overrides=crew_ov,
            )

            outcome = solve_scenario(scenario)
            tasks = expand_tasks(scenario)

            # Brute-force optimum
            best_bf = math.inf
            domains = []
            for t in tasks:
                dom = [n for n in range(4) if scenario.is_night_open(t.facility_id, n)] + [None]
                domains.append(dom)

            for combo in product(*domains):
                assign = {t.task_id: n for t, n in zip(tasks, combo)}
                # Check precedence, per-night crew, and conflicts
                valid = True
                per_night: dict[int, list[str]] = {}
                for t, n in zip(tasks, combo):
                    if n is None:
                        continue
                    if t.after_task_id is not None:
                        pn = assign[t.after_task_id]
                        if pn is None or n <= pn:
                            valid = False
                            break
                    used = per_night.setdefault(n, [])
                    if len(used) >= scenario.crew_for_night(n):
                        valid = False
                        break
                    if any(other in conflicts[t.facility_id] for other in used):
                        valid = False
                        break
                    used.append(t.facility_id)
                if not valid:
                    continue
                total = sum(task_cost(scenario, model, t, n) for t, n in zip(tasks, combo))
                if total < best_bf:
                    best_bf = total

            self.assertAlmostEqual(
                outcome.total_cost,
                best_bf,
                places=3,
                msg=f"Mismatch on random case #{case_idx}",
            )


class PosterScenariosAndContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.start = date(2026, 12, 24)
        self.engine = DecisionEngine(
            start_date=self.start, shared_dir=DEFAULT_SHARED_DIR, default_crew=2
        )

    def test_baseline_2026_12_24_matches_poster_and_shared_contract(self):
        res = self.engine.generate_plan()
        self.assertTrue(res.feasible)
        self.assertTrue(res.validation.passed, res.validation.errors)
        self.assertEqual(res.metrics.scheduled_orders, 8)
        self.assertEqual(res.metrics.scheduled_visits, 12)
        self.assertEqual(res.metrics.high_risk_within_48h, 4)
        self.assertEqual(res.metrics.total_high_risk, 4)
        self.assertAlmostEqual(res.metrics.avg_delay_min, 2.28, delta=0.15)

        # Verify Poster Section 05 initial night-0 assignment: W005 (T1) & W008 (E1)
        self.assertEqual(res.assignments["W005"], 0)
        self.assertEqual(res.assignments["W008"], 0)
        self.assertEqual(res.assignments["W004"], 1)
        self.assertEqual(res.assignments["W001"], 1)

        # Verify TJagent SharedDataContractTest invariants
        orders_by_id = {o.order_id: o for o in load_work_orders(DEFAULT_SHARED_DIR)}
        facs_by_id = {f.id: f for f in load_facilities(DEFAULT_SHARED_DIR)}
        horizon_start = min(datetime.fromisoformat(it.start) for it in res.plan)
        deadline = horizon_start + timedelta(hours=48)
        for o in orders_by_id.values():
            if o.severity >= 0.7:
                first_item = next(it for it in res.plan if it.order_id == o.order_id and it.visit == 1)
                second_item = next(it for it in res.plan if it.order_id == o.order_id and it.visit == 2)
                self.assertLessEqual(datetime.fromisoformat(first_item.start), deadline)
                self.assertLess(first_item.start, second_item.start)
                self.assertIn(o.facility_id, facs_by_id)

    def test_scenario_1_friday_b1_block_moves_4_items(self):
        """Poster Scenario 1: '周五晚南浦大桥不能封道' -> W001 moves to Thu, 4 items adjusted."""
        self.engine.generate_plan()
        res = self.engine.replan_with_constraints(
            add_blocks=[FacilityBlock("B1", 1, "周五晚南浦大桥不能封道")]
        )
        self.assertTrue(res.feasible)
        self.assertTrue(res.validation.passed, res.validation.errors)
        self.assertEqual(res.assignments["W001"], 0)
        self.assertEqual(res.assignments["W004"], 0)
        self.assertEqual(res.assignments["W005"], 1)
        self.assertEqual(res.assignments["W008"], 1)
        self.assertIsNotNone(res.diff)
        assert res.diff is not None
        self.assertEqual(res.diff.moved_count, 4)

    def test_scenario_2_new_sensor_data_w010_and_auto_recovery(self):
        """Poster Scenario 2: Upload new W010 sensor data -> severity 1.00 -> infeasible at crew=2 -> auto-recovers."""
        self.engine.generate_plan()
        w010 = self.engine.scenario.order_map()["W010"].to_dict()
        w010["severity"] = 1.0
        w010["confidence"] = 0.92
        w010["evidence"]["visual"]["score"] = 0.98
        w010["evidence"]["vibration"]["score"] = 0.91

        infeasible_res = self.engine.replan_with_work_order_update(w010, auto_recover=False)
        self.assertFalse(infeasible_res.feasible)
        self.assertGreater(len(infeasible_res.recovery_options), 0)

        recovered = self.engine.apply_recovery_option(infeasible_res.recovery_options[0])
        self.assertTrue(recovered.feasible)
        self.assertTrue(recovered.validation.passed, recovered.validation.errors)
        self.assertEqual(recovered.metrics.total_high_risk, 5)
        self.assertEqual(recovered.metrics.high_risk_within_48h, 5)
        self.assertIsNotNone(recovered.assignments["W010"])
        self.assertIsNotNone(recovered.assignments["W010-2"])
        self.assertLess(recovered.assignments["W010"], recovered.assignments["W010-2"])

    def test_scenario_3_construction_feedback_w008_three_visits(self):
        """Poster Scenario 3: 'W008 没修好，还是高风险' -> 3rd visit spawned, Saturday continuation."""
        self.engine.generate_plan()
        res = self.engine.replan_with_feedback(
            ConstructionFeedback(
                order_id="W008",
                visit=1,
                residual_severity=0.85,
                completed_night=0,
                note="W008 没修好，还是高风险",
            ),
            auto_recover=True,
        )
        self.assertTrue(res.feasible)
        self.assertTrue(res.validation.passed, res.validation.errors)
        self.assertEqual(res.assignments["W008"], 0)
        self.assertIn("W008-2", res.assignments)
        self.assertIn("W008-3", res.assignments)
        n1, n2, n3 = res.assignments["W008"], res.assignments["W008-2"], res.assignments["W008-3"]
        self.assertIsNotNone(n2)
        self.assertIsNotNone(n3)
        self.assertLess(n1, n2)
        self.assertLess(n2, n3)
        # Visit 2 must happen urgently within 48h of failed Visit 1 (night <= 2, Saturday)
        self.assertLessEqual(n2, 2)

    def test_validator_catches_rule_violations(self):
        res = self.engine.generate_plan()
        good_plan = [it.to_dict() for it in res.plan]
        self.assertTrue(validate_plan(good_plan, self.engine.scenario).passed)

        # Violation 1: Rainy night (2026-12-28T00:00 is Sunday night, rain 3.2 mm/h)
        bad_rain = [dict(r) for r in good_plan]
        bad_rain[0]["start"] = "2026-12-28T00:00"
        bad_rain[0]["end"] = "2026-12-28T05:00"
        rep_rain = validate_plan(bad_rain, self.engine.scenario)
        self.assertFalse(rep_rain.passed)
        self.assertTrue(any("降雨" in e for e in rep_rain.errors))

        # Violation 2: Adjacent facility conflict (put W001 on night 0 with W005/W008)
        bad_conflict = [dict(r) for r in good_plan]
        for r in bad_conflict:
            if r["order_id"] == "W001" and r["visit"] == 1:
                r["start"] = "2026-12-25T00:00"
                r["end"] = "2026-12-25T05:00"
        rep_conf = validate_plan(bad_conflict, self.engine.scenario)
        self.assertFalse(rep_conf.passed)
        self.assertTrue(any("冲突" in e or "上限" in e for e in rep_conf.errors))

        # Violation 3: Missing 2nd visit for high-risk order
        bad_missing = [r for r in good_plan if not (r["order_id"] == "W005" and r["visit"] == 2)]
        rep_miss = validate_plan(bad_missing, self.engine.scenario)
        self.assertFalse(rep_miss.passed)
        self.assertTrue(any("W005 第 2 次" in e for e in rep_miss.errors))

    def test_explain_reviews_and_decision_analysis(self):
        self.engine.generate_plan()
        exp = self.engine.explain_order("W004")
        self.assertEqual(exp["order_id"], "W004")
        self.assertTrue(exp["need_review"])
        self.assertEqual(len(exp["scheduled_visits"]), 2)

        reviews = self.engine.get_reviews()
        self.assertEqual(len(reviews), 5)
        self.assertEqual(reviews[0]["order_id"], "W004")

        postpone = self.engine.analyze_postponement()
        self.assertGreater(len(postpone), 0)
        contingencies = self.engine.analyze_contingencies()
        self.assertGreater(len(contingencies), 0)
        prefs = self.engine.compare_preferences()
        self.assertEqual(len(prefs), 4)


class HTTPServiceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_stdlib_server(
            host="127.0.0.1",
            port=0,
            shared_dir=DEFAULT_SHARED_DIR,
            start_date=date(2026, 12, 24),
            default_crew=2,
        )
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _request(self, method: str, path: str, payload: dict | None = None) -> tuple[int, dict | list]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data is not None else {},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_end_to_end_http_workflow(self):
        code, health = self._request("GET", "/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")

        code, plan_res = self._request("GET", "/plan")
        self.assertEqual(code, 200)
        self.assertTrue(plan_res["feasible"])
        self.assertEqual(len(plan_res["plan"]), 12)

        code, raw_plan = self._request("GET", "/shared/plan.json")
        self.assertEqual(code, 200)
        self.assertIsInstance(raw_plan, list)
        self.assertEqual(len(raw_plan), 12)

        code, val = self._request("POST", "/validate", {"plan": raw_plan})
        self.assertEqual(code, 200)
        self.assertTrue(val["passed"])

        code, replanned = self._request(
            "POST",
            "/replan/constraint",
            {"add_blocks": [{"facility_id": "B1", "night": 1, "reason": "周五晚南浦大桥不能封道"}]},
        )
        self.assertEqual(code, 200)
        self.assertTrue(replanned["feasible"])
        self.assertEqual(replanned["diff"]["moved_count"], 4)

        code, exp = self._request("GET", "/orders/W004/explain")
        self.assertEqual(code, 200)
        self.assertEqual(exp["order_id"], "W004")

        code, not_found = self._request("GET", "/orders/W999/explain")
        self.assertEqual(code, 404)

        code, reviews = self._request("GET", "/reviews")
        self.assertEqual(code, 200)
        self.assertEqual(len(reviews), 5)

        code, conflicts = self._request("GET", "/region/conflicts")
        self.assertEqual(code, 200)
        self.assertIn("T1", conflicts["conflicts"])

        code, prefs = self._request("GET", "/analysis/preferences")
        self.assertEqual(code, 200)
        self.assertEqual(len(prefs), 4)

        # Reset and test construction feedback endpoint
        code, reset_res = self._request("POST", "/reset", {"start_date": "2026-12-24"})
        self.assertEqual(code, 200)
        self.assertTrue(reset_res["feasible"])

        code, fb_res = self._request(
            "POST",
            "/replan/feedback",
            {
                "order_id": "W008",
                "visit": 1,
                "residual_severity": 0.85,
                "completed_night": 0,
                "note": "W008 没修好，还是高风险",
                "auto_recover": True,
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(fb_res["feasible"])
        self.assertIn("W008-3", fb_res["assignments"])


if __name__ == "__main__":
    unittest.main()
