"""python -m unittest -v perception.fusion.test_compare"""

import unittest

import numpy as np

from perception.fusion.compare import compare, magnitude_percentile, rank_facilities, summarise
from perception.fusion.fuse import FusionPolicy, OrderFusion, fuse_order

REFERENCE = {"visual": list(np.linspace(0, .08, 101)), "audio": list(np.linspace(1, 3, 101)),
             "vibration": list(np.linspace(0, 5, 101))}


def row(oid, severity, percentile, confidence=.95):
    return {"order_id": oid, "severity": severity, "severity_percentile": percentile, "confidence": confidence}


class CompareTest(unittest.TestCase):
    def setUp(self):
        self.policy = FusionPolicy.symmetric(dict(visual=.95, audio=.95, vibration=.95))

    def order(self, oid, modality, score, key, value, facility="T1"):
        o = OrderFusion(oid, facility, "crack", evidence={modality: {"score": score, "note": ""}},
                        measures={modality: {key: value}})
        return fuse_order(o, self.policy)

    def test_tiny_crack_and_strong_fan(self):
        crack = self.order("W001", "visual", 1.0, "dark_fraction", .005)
        fan = self.order("W002", "audio", .99, "u", 2.8)
        t1 = rank_facilities([crack, fan], REFERENCE)[0]
        self.assertGreaterEqual(crack.probability, fan.probability)  # the probability alone does not separate them
        self.assertEqual([r["order_id"] for r in t1["ranking"]], ["W002", "W001"])
        self.assertEqual(t1["comparisons"][0]["verdict"], "clear")
        self.assertEqual(t1["single_source_orders"], ["W001", "W002"])
        self.assertEqual(t1["sources"], {"visual": ["W001"], "audio": ["W002"], "vibration": []})

    def test_large_crack_and_slight_fan(self):
        t1 = rank_facilities([self.order("W001", "visual", 1.0, "dark_fraction", .06),
                              self.order("W002", "audio", .62, "u", 1.1)], REFERENCE)[0]
        self.assertEqual(t1["comparisons"][0]["more_severe"], "W001")
        self.assertEqual(t1["comparisons"][0]["verdict"], "clear")

    def test_verdicts(self):
        self.assertEqual(compare(row("a", .5, .5), row("b", .9, .9))["more_severe"], "b")
        self.assertEqual(compare(row("a", .9, .9), row("b", .5, .5))["ratio"], 1.8)
        self.assertEqual(compare(row("a", .9, .5), row("b", .5, .9))["verdict"], "tentative")
        self.assertEqual(compare(row("a", .9, .9), row("b", .85, .5))["verdict"], "tentative")
        self.assertEqual(compare(row("a", .9, .9, .47), row("b", .1, .1))["verdict"], "tentative")
        self.assertEqual(compare(row("a", .3, .3), row("b", 0, 0))["verdict"], "both_low")
        self.assertIsNone(compare(row("a", .9, .9), row("b", 0, 0))["ratio"])
        self.assertEqual(compare(row("a", .9, None), row("b", .1, None))["verdict"], "tentative")

    def test_percentile(self):
        self.assertAlmostEqual(magnitude_percentile("visual", {"score": .9, "dark_fraction": .04}, REFERENCE), .5)
        self.assertEqual(magnitude_percentile("visual", {"score": .1, "dark_fraction": .04}, REFERENCE), 0)
        self.assertEqual(magnitude_percentile("audio", {"score": .99, "u": 9}, REFERENCE), 1)
        self.assertEqual(magnitude_percentile("vibration", {"score": .9}, REFERENCE), 0)

    def test_without_magnitude_or_reference(self):
        s = summarise("a", {"visual": {"score": .9}}, .9, {"visual": None}, .9, .9, None)
        self.assertIsNone(s["degree"])
        self.assertIsNone(s["main_source"])
        self.assertIsNone(s["severity_percentile"])


if __name__ == "__main__":
    unittest.main()
