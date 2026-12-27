import json
import unittest
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "shared"
SOURCES = ("visual", "audio", "vibration")


def load_json(name):
    return json.loads((SHARED / name).read_text(encoding="utf-8"))


class SharedDataContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work_orders = load_json("work_orders.json")
        cls.facilities = load_json("facilities.json")
        cls.plan = (
            load_json("plan.json") if (SHARED / "plan.json").exists() else None
        )
        cls.facility_by_id = {
            facility["id"]: facility for facility in cls.facilities
        }
        cls.work_order_by_id = {
            work_order["order_id"]: work_order for work_order in cls.work_orders
        }

    def require_plan(self):
        if self.plan is None:
            self.skipTest("shared/plan.json is not available yet")

    def test_work_order_fields_and_ranges(self):
        self.assertEqual(len(self.work_orders), 10)
        for work_order in self.work_orders:
            self.assertIn(work_order["facility_id"], self.facility_by_id)
            self.assertGreaterEqual(work_order["severity"], 0)
            self.assertLessEqual(work_order["severity"], 1)
            self.assertGreaterEqual(work_order["confidence"], 0)
            self.assertLessEqual(work_order["confidence"], 1)
            self.assertEqual(set(work_order["evidence"]), set(SOURCES))
            self.assertIsInstance(work_order["need_review"], bool)

    def test_review_rule(self):
        # Low confidence or a single source must be reviewed. Perception may flag
        # additional orders (e.g. defect types the detectors cannot confirm), so
        # need_review=True without these conditions is allowed.
        for work_order in self.work_orders:
            available_sources = sum(
                work_order["evidence"][source] is not None for source in SOURCES
            )
            required_review = (
                work_order["confidence"] < 0.6 or available_sources == 1
            )
            if required_review:
                self.assertTrue(work_order["need_review"])

    def test_region_map(self):
        region = load_json("region_map.json")
        self.assertIn("OpenStreetMap", region["attribution"])
        types = {"facility": "MultiLineString", "road": "MultiLineString", "place": "Point", "water": "LineString"}
        facilities = {}
        for feature in region["features"]:
            kind, geometry = feature["properties"]["kind"], feature["geometry"]
            self.assertEqual(geometry["type"], types[kind])
            lines = [[geometry["coordinates"]]] if kind == "place" else [geometry["coordinates"]] if kind == "water" else geometry["coordinates"]
            for longitude, latitude in (point for line in lines for point in line):
                self.assertTrue(121.4 < longitude < 121.6 and 31.1 < latitude < 31.3)
            if kind == "facility":
                facilities[feature["properties"]["id"]] = feature["properties"]["name"]
        self.assertEqual(facilities, {i: f["name"] for i, f in self.facility_by_id.items()})

    def test_neighbors_are_mutual(self):
        for facility_id, facility in self.facility_by_id.items():
            for other in facility["neighbors"]:
                self.assertIn(facility_id, self.facility_by_id[other]["neighbors"])

    def test_plan_covers_all_work_orders(self):
        self.require_plan()
        # Low-risk orders may be left out of the week. High-risk orders need two visits.
        nights = {}
        for item in self.plan:
            visits = nights.setdefault(item["order_id"], {})
            self.assertNotIn(item.get("visit", 1), visits)
            visits[item.get("visit", 1)] = item["start"]
        self.assertLessEqual(set(nights), set(self.work_order_by_id))
        for order_id, work_order in self.work_order_by_id.items():
            visits = nights.get(order_id, {})
            if work_order["severity"] >= 0.4:
                self.assertIn(1, visits)
            if work_order["severity"] >= 0.7:
                self.assertLess(visits[1], visits[2])

    def test_work_windows_and_daily_limits(self):
        self.require_plan()
        jobs_per_day = Counter()
        facilities_per_day = {}
        for item in self.plan:
            start = datetime.fromisoformat(item["start"])
            end = datetime.fromisoformat(item["end"])
            self.assertLess(start, end)
            self.assertGreaterEqual(start.hour, 0)
            self.assertLessEqual(end.time(), datetime(2000, 1, 1, 5, 0).time())

            day = start.date().isoformat()
            jobs_per_day[day] += 1
            facility_id = self.work_order_by_id[item["order_id"]]["facility_id"]
            facilities_per_day.setdefault(day, set()).add(facility_id)

        self.assertLessEqual(max(jobs_per_day.values()), 2)
        for facility_ids in facilities_per_day.values():
            for facility_id in facility_ids:
                neighbors = set(self.facility_by_id[facility_id]["neighbors"])
                self.assertFalse(neighbors & facility_ids)

    def test_high_risk_within_48_hours(self):
        self.require_plan()
        horizon_start = min(
            datetime.fromisoformat(item["start"]) for item in self.plan
        )
        deadline = horizon_start + timedelta(hours=48)
        plan_by_id = {item["order_id"]: item for item in self.plan if item.get("visit", 1) == 1}
        for work_order in self.work_orders:
            if work_order["severity"] >= 0.7:
                start = datetime.fromisoformat(
                    plan_by_id[work_order["order_id"]]["start"]
                )
                self.assertLessEqual(start, deadline)


if __name__ == "__main__":
    unittest.main()
