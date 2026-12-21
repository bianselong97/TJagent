"""python -m unittest -v perception.evidence.test_evidence (run perception.evidence and perception.run first)."""

import json
import unittest

from perception.fusion.fuse import MODALITIES
from perception.paths import PROCESSED_DIR

FOLDER = PROCESSED_DIR / "fusion"
ORDERS = FOLDER / "work_orders.json"
VIEWER = FOLDER / "evidence" / "index.html"


@unittest.skipUnless(VIEWER.exists(), "run python -m perception.evidence and python -m perception.run first")
class ViewerTest(unittest.TestCase):
    def test_every_evidence_item_has_a_figure(self):
        orders = json.loads(ORDERS.read_text(encoding="utf-8"))
        page = VIEWER.read_text(encoding="utf-8")
        for order in orders:
            oid = order["order_id"]
            self.assertIn(f'id="{oid}"', page)
            for m in MODALITIES:
                item = order["evidence"][m]
                if item is None:
                    continue
                self.assertEqual(item["figure"], f"evidence/{oid}/{m}.png")
                figure = FOLDER / item["figure"]
                self.assertGreater(figure.stat().st_size, 1000)
                self.assertIn(f'src="{oid}/{m}.png"', page)
                if m == "audio" and order["defect_type"] in ("equipment_noise", "water_leakage"):  # fan recordings
                    self.assertGreater(figure.with_suffix(".wav").stat().st_size, 1000)

    def test_page_is_offline(self):
        page = VIEWER.read_text(encoding="utf-8")
        for token in ('src="http', "src='http", 'href="http', "fetch("):
            self.assertNotIn(token, page)


if __name__ == "__main__":
    unittest.main()
