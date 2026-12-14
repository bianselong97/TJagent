"""python -m unittest -v perception.fusion.test_severity"""

import unittest

from perception.fusion.fuse import FusionPolicy, assess, degree
from perception.schema.validate import severity_level


class SeverityTest(unittest.TestCase):
    def setUp(self):
        self.policy = FusionPolicy.symmetric(dict(visual=.95, audio=.95, vibration=.95), aligned=True)

    def test_degree_saturation_and_invalid(self):
        for source, key, anchor in [("visual", "dark_fraction", .05), ("audio", "u", 2), ("vibration", "change_pct", 5)]:
            self.assertEqual(degree(source, {"score": .99, key: 2 * anchor}), 1)
            self.assertEqual(degree(source, {"score": .99, key: 0}), 0)
            self.assertIsNone(degree(source, {"score": .99}))
            with self.assertRaises(ValueError):
                degree(source, {"score": .99, key: float("nan")})
        self.assertEqual(degree("visual", {"score": .01, "dark_fraction": .25}), 0)
        self.assertEqual(degree("audio", {"score": .1, "u": -1}), 0)

    def test_magnitude_changes_severity_not_detection(self):
        lo, hi = [assess({"visual": dict(score=.95, dark_fraction=d)}, self.policy) for d in (.01, .04)]
        self.assertEqual(lo["probability"], hi["probability"])
        self.assertLess(lo["severity"], hi["severity"])
        self.assertAlmostEqual(hi["severity"], hi["probability"] * .8)
        self.assertTrue(lo["need_review"] and hi["need_review"])
        self.assertEqual([severity_level(v) for v in (.39, .4, .69, .7)], ["low", "medium", "medium", "high"])

    def test_review_reasons(self):
        quiet = {m: dict(score=.01, **{k: 0}) for m, k in (("visual", "dark_fraction"), ("audio", "u"))}
        self.assertFalse(assess(quiet, self.policy)["need_review"])
        self.assertTrue(assess(quiet, self.policy, limitations=["unsupported"])["need_review"])
        alarm_low = {"visual": dict(score=.9, dark_fraction=.001), "audio": dict(score=.9, u=.1)}
        r = assess(alarm_low, self.policy)
        self.assertLess(round(r["severity"], 2), .5)
        self.assertTrue(r["need_review"])

    def test_missing_magnitude_falls_back_to_probability(self):
        r = assess({"visual": dict(score=.9), "audio": dict(score=.9)}, self.policy)
        self.assertIsNone(r["degree"])
        self.assertEqual(r["severity"], r["probability"])
        self.assertTrue(r["need_review"])


if __name__ == "__main__":
    unittest.main()
