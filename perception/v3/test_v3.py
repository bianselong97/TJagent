"""Run with python -m unittest perception.v3.test_v3 after the demo build."""
import csv
import json
import unittest
from collections import Counter

from perception.fusion.fuse import FusionPolicy
from perception.paths import PROCESSED_DIR
from perception.schema.validate import check_rules, check_schema, severity_level
from .risk import assess, intensity
from .stress import summarize


class RiskTest(unittest.TestCase):
    def setUp(self):
        self.p = FusionPolicy.symmetric(dict(visual=.95, audio=.95, vibration=.95), aligned=True)

    def test_saturation_and_invalid(self):
        for source, anchor in [("visual", .05), ("audio", 2), ("vibration", 5)]:
            self.assertEqual(intensity(source, .99, 2 * anchor), 1)
            self.assertEqual(intensity(source, .99, 0), 0)
            with self.assertRaises(ValueError):
                intensity(source, .99, float("nan"))
        self.assertEqual(intensity("visual", .01, .25), 0)
        self.assertEqual(intensity("audio", .1, -1), 0)

    def test_detection_unchanged(self):
        lo, hi = [assess({"visual": dict(score=.95, measure=d)}, self.p) for d in (.01, .04)]
        self.assertEqual(lo["probability"], hi["probability"])
        self.assertLess(lo["severity"], hi["severity"])
        self.assertTrue(lo["need_review"] and hi["need_review"])
        self.assertEqual([severity_level(v) for v in (.39,.4,.69,.7)], ["low","medium","medium","high"])

    def test_missing_and_review(self):
        self.assertIsNone(assess({}, self.p)["severity"])
        missing = summarize([(True, {}), (False, {})], self.p)
        self.assertEqual((missing["review"], missing["abstain"], missing["accuracy"]), (2, 2, None))
        case = {m: dict(score=.01, measure=0) for m in ("visual","audio")}
        self.assertTrue(assess(case, self.p, limitations=["unsupported"])["need_review"])


class ReleaseTest(unittest.TestCase):
    out = PROCESSED_DIR / "v3"

    def read(self, name):
        return json.loads((self.out / name).read_text(encoding="utf8"))

    def test_orders(self):
        orders = self.read("work_orders.json")
        traces = self.read("explanations.json")
        self.assertEqual(len(orders), 10)
        self.assertEqual(check_rules(orders) + check_schema(orders), [])
        self.assertEqual(set(t["level"] for t in traces.values()), {"high","medium","low"})
        self.assertEqual(len(traces["W008"]["samples"]), 3)
        self.assertTrue(traces["W007"]["need_review"])
        for order in orders:
            t = traces[order["order_id"]]
            self.assertEqual(round(t["probability"] * t["degree"], 2), order["severity"])
            self.assertEqual(t["need_review"], bool(t["reasons"]))
            for key, item in order["evidence"].items():
                if item is not None:
                    path = self.out / item["figure"]
                    self.assertGreater(path.stat().st_size, 1000)
                    if key == "audio":
                        self.assertGreater(path.with_suffix(".wav").stat().st_size, 1000)

    def test_stress(self):
        with (self.out / "robustness.csv").open(encoding="utf8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(Counter(r["family"] for r in rows), dict(conflict=8, coverage=8, noise=4))
        self.assertEqual(len(set(r["scenario"] for r in rows)), 20)
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in ("tp","tn","fp","fn","abstain")), int(r["n"]))
            self.assertLessEqual(int(r["missed_without_review"]), int(r["fn"]))
            if r["scenario"] == "keep_000":
                self.assertEqual(r["review"], r["n"])
                self.assertEqual(r["abstain"], r["n"])
                self.assertEqual(r["accuracy"], "")
