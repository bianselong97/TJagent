"""Tests of the scheduling module: python -m unittest scheduling.test_scheduling"""

import copy
import importlib.util
import random
import unittest
from datetime import date, timedelta

from scheduling import SHARED_DIR, evaluate, weather
from scheduling.plan import check, current, load, night_rain, read_case, records
from scheduling.region import Region
from scheduling.solver import SKIP, overdue, solve

START = date(2026, 12, 24)                 # a Thursday
NAMES = {f["id"]: f["name"] for f in load("facilities.json")}


class RegionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map = load("region_map.json")
        cls.region = Region(cls.map, list(NAMES))

    def test_conflicts_agree_with_facilities(self):
        self.assertEqual(self.region.conflicts(), {f["id"]: f["neighbors"] for f in load("facilities.json")})

    def test_reasons(self):
        pair = self.region.pair
        self.assertEqual(pair["T1"]["B1"]["via"], ["B1"])                  # the detour of the bridge uses the tunnel
        self.assertEqual(pair["T1"]["B2"]["share"], ["打浦路隧道"])
        self.assertTrue(pair["B1"]["E1"]["near"] and pair["B2"]["E1"]["near"])
        self.assertAlmostEqual(self.region.detour["B1"]["extra"], 6.5, delta=0.05)

    def test_facility_missing_on_the_map(self):
        data = {**self.map, "features": [x for x in self.map["features"] if x["properties"].get("id") != "B2"]}
        with self.assertRaisesRegex(ValueError, "B2"):
            Region(data, list(NAMES))


class SolverTest(unittest.TestCase):
    def setUp(self):
        self.case = read_case(START)

    def test_every_weekday_gives_a_valid_schedule(self):
        for n in range(7):
            start = START + timedelta(days=n)
            plan, late = current(start)
            self.assertEqual((late, check(plan, read_case(start))), ([], []))

    def test_third_job_per_night_places_every_order(self):
        plan = solve(self.case.change(crew=3))
        self.assertNotIn(None, plan.values())

    def test_rain_and_blocked_nights(self):
        rainy = self.case.change(rain=[5] + self.case.rain[1:], blocks=frozenset({("B1", 1)}))
        plan = solve(rainy)
        self.assertNotIn(0, plan.values())
        self.assertNotEqual(plan["W001"], 1)
        self.assertTrue(overdue(rainy, plan))                              # one night is not enough for four high-risk orders

    def test_no_night_at_all(self):
        plan = solve(self.case.change(rain=[9] * 7))
        self.assertEqual(set(plan.values()), {None})

    def test_change_keeps_the_schedule_when_possible(self):
        base = solve(self.case)
        self.assertEqual(solve(self.case, base), base)

    def test_delay_grows_with_traffic(self):
        busy = self.case.change(traffic={**self.case.traffic, "load": {f: 0.7 for f in NAMES}})
        self.assertGreater(busy.delay("T1", 0), self.case.delay("T1", 0))
        self.assertAlmostEqual(self.case.delay("T1", 0), 12 * 0.15 * (0.96 ** 4 - 0.48 ** 4))

    def test_costs_keep_the_order_of_the_rules(self):
        first = self.case.jobs()[0]
        self.assertLess(self.case.cost(first, 6), SKIP["high"])            # late is still better than not at all

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "scipy is not installed")
    def test_same_cost_as_an_integer_programme(self):
        rnd = random.Random(7)
        for _ in range(60):
            case = evaluate.random_case(rnd, self.case)
            old = solve(case.change(rain=[0] * 7)) if rnd.random() < 0.5 else None
            self.assertAlmostEqual(case.total(solve(case, old), old), evaluate.integer_programme(case, old), places=4)


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.case = read_case(START)
        self.plan = records(self.case, solve(self.case), NAMES)

    def broken(self, change):
        plan = copy.deepcopy(self.plan)
        change(plan, {(r["order_id"], r["visit"]): r for r in plan})
        return "\n".join(check(plan, self.case))

    def test_fields(self):
        for r in self.plan:
            self.assertEqual(list(r), ["order_id", "visit", "start", "end", "lanes_closed", "est_delay_min", "reasons", "review_points"])
        points = {r["order_id"]: r["review_points"] for r in self.plan if r["visit"] == 1}
        for o in load("work_orders.json"):
            if o["order_id"] in points:
                self.assertEqual(bool(points[o["order_id"]]), o["need_review"])

    def test_check_finds_each_problem(self):
        def move(key, day):
            return lambda plan, by: by[key].update(start=f"{day}T00:00", end=f"{day}T05:00")
        self.assertEqual(self.broken(lambda plan, by: None), "")
        self.assertIn("48 小时", self.broken(move(("W001", 1), "2026-12-30")))
        self.assertIn("不能同夜封道", self.broken(move(("W001", 1), "2026-12-25")))
        self.assertIn("超过每晚 2 个", self.broken(move(("W009", 1), "2026-12-25")))
        self.assertIn("降雨", self.broken(move(("W009", 1), "2026-12-28")))
        self.assertIn("第 2 次施工", self.broken(move(("W005", 2), "2026-12-25")))
        self.assertIn("不在 7 天内", self.broken(move(("W009", 1), "2027-01-02")))
        self.assertIn("00:00–05:00", self.broken(lambda plan, by: by["W009", 1].update(end="2026-12-29T06:00")))
        self.assertIn("中风险", self.broken(lambda plan, by: plan.remove(by["W009", 1])))
        self.assertIn("没有这张工单", self.broken(lambda plan, by: by["W009", 1].update(order_id="W099")))

    def test_published_plan(self):
        self.assertTrue((SHARED_DIR / "plan.json").exists())


class WeatherTest(unittest.TestCase):
    def test_wettest_hour_of_the_working_time(self):
        hours = [f"2026-12-25T{h:02d}:00" for h in range(24)]
        rain = [9, 0, 1.24, 0, 0, 0.3] + [7] * 18                          # the values at 00:00 and from 06:00 on are outside
        self.assertEqual(weather.nights({"time": hours, "precipitation": rain}), {"2026-12-25": 1.2})
        self.assertEqual(weather.nights({"time": hours, "precipitation": [None] * 24}), {})

    def test_forecast_needs_all_seven_nights(self):
        days = {(START + timedelta(days=n + 1)).isoformat(): 0.1 * n for n in range(7)}
        data = {"scenario_mm_h": [1] * 7, "forecast": {"nights": days}}
        self.assertEqual(night_rain(data, START), list(days.values()))
        self.assertEqual(night_rain(data, START + timedelta(days=1)), [1] * 7)
        self.assertEqual(night_rain({**data, "forecast": None}, START), [1] * 7)


if __name__ == "__main__":
    unittest.main()
