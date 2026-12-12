"""python -m unittest -v perception.evidence.test_evidence (run python -m perception.evidence first)."""

import json
import unittest

from perception.evidence.__main__ import OUT_DIR
from perception.fusion.fuse import MODALITIES
from perception.paths import PROCESSED_DIR

ORDERS = PROCESSED_DIR / "fusion" / "work_orders.json"


@unittest.skipUnless((OUT_DIR / "index.html").exists(), "run python -m perception.evidence first")
class ViewerTest(unittest.TestCase):
    def test_every_evidence_item_has_a_figure(self):
        orders = json.loads(ORDERS.read_text(encoding="utf-8"))
        page = (OUT_DIR / "index.html").read_text(encoding="utf-8")
        for order in orders:
            oid = order["order_id"]
            self.assertIn(f'id="{oid}"', page)
            for m in MODALITIES:
                if order["evidence"][m] is None:
                    continue
                figure = OUT_DIR / oid / f"{m}.png"
                self.assertGreater(figure.stat().st_size, 1000)
                if m == "audio":
                    self.assertGreater(figure.with_suffix(".wav").stat().st_size, 1000)

    def test_page_is_offline(self):
        page = (OUT_DIR / "index.html").read_text(encoding="utf-8")
        for token in ('src="http', "src='http", 'href="http', "fetch("):
            self.assertNotIn(token, page)


if __name__ == "__main__":
    unittest.main()
