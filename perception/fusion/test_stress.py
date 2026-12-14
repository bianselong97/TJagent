"""python -m unittest -v perception.fusion.test_stress (output checks need fusion.stress first)."""

import csv
import unittest
from collections import Counter

from perception.fusion.fuse import FusionPolicy
from perception.fusion.stress import FUSION_DIR, summarize


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.policy = FusionPolicy.symmetric(dict(visual=.95, audio=.95, vibration=.95), aligned=True)

    def test_missing_evidence_is_abstained_and_reviewed(self):
        r = summarize([(True, {}), (False, {})], self.policy)
        self.assertEqual((r["review"], r["abstain"], r["accuracy"], r["recall"]), (2, 2, None, None))

    def test_counts(self):
        abnormal = dict(visual=dict(score=.95, dark_fraction=.06, supports_normal=True),
                        audio=dict(score=.95, u=3.0, supports_normal=True),
                        vibration=dict(score=.95, change_pct=6.0, supports_normal=False))
        normal = dict(visual=dict(score=.02, dark_fraction=0., supports_normal=True),
                      audio=dict(score=.02, u=0., supports_normal=True),
                      vibration=dict(score=.02, change_pct=0., supports_normal=True))
        r = summarize([(True, abnormal), (False, normal), (True, normal)], self.policy)
        self.assertEqual((r["tp"], r["tn"], r["fn"], r["fp"]), (1, 1, 1, 0))
        self.assertEqual(r["missed_without_review"], 1)
        self.assertEqual(r["high"], 1)


@unittest.skipUnless((FUSION_DIR / "robustness.csv").exists(), "run python -m perception.fusion.stress first")
class OutputTest(unittest.TestCase):
    def test_robustness_table(self):
        with open(FUSION_DIR / "robustness.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(Counter(r["family"] for r in rows), dict(conflict=8, coverage=8, noise=4))
        self.assertEqual(len({r["scenario"] for r in rows}), 20)
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in ("tp", "tn", "fp", "fn", "abstain")), int(r["n"]))
            self.assertLessEqual(int(r["missed_without_review"]), int(r["fn"]))
            if r["scenario"] == "keep_000":
                self.assertEqual(r["review"], r["n"])
                self.assertEqual(r["abstain"], r["n"])
                self.assertEqual(r["accuracy"], "")


if __name__ == "__main__":
    unittest.main()
