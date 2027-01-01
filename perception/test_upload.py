"""python -m unittest -v perception.test_upload (needs the trained models and the raw datasets)."""

import base64
import io
import json
import threading
import unittest
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image

from perception.audio import impact_echo
from perception.audio.spectral import CHECKPOINT, ZIP_PATH
from perception.fusion.fuse import RELIABILITY_PATH
from perception.paths import DATA_DIR, IE2020_RAW, KW51_MODES, UORED_RAW
from perception.schema.validate import check_rules, check_schema
from perception.vibration import bearing
from perception.visual.common import IMAGE_ROOT
from perception.visual.portable import WEIGHTS_PATH

READY = all(p.exists() for p in (CHECKPOINT, ZIP_PATH, RELIABILITY_PATH, KW51_MODES, IMAGE_ROOT, WEIGHTS_PATH,
                                     IE2020_RAW, UORED_RAW, impact_echo.CHECKPOINT, bearing.CHECKPOINT))


def as_file(name: str, raw: bytes) -> dict:
    return {"name": name, "data": base64.b64encode(raw).decode()}


def wav(samples, rate) -> bytes:
    out = io.BytesIO()
    sf.write(out, samples, rate, format="WAV")
    return out.getvalue()


@unittest.skipUnless(READY, "trained models or raw datasets missing")
class UploadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from perception.upload import Assessor
        cls.assessor = Assessor()
        mapping = pd.read_csv(DATA_DIR / "mapping.csv", dtype=str)
        cls.rows = {(r.order_id, r.modality): r for r in mapping.itertuples()}
        cls.modes = pd.read_csv(KW51_MODES, parse_dates=["timestamp"]).set_index("timestamp")

    def sample(self, order_id: str, modality: str) -> dict:
        """The mapped sample of an order, as a user would upload it."""
        row = self.rows[order_id, modality]
        if modality == "visual":
            return as_file("photo.jpg", (IMAGE_ROOT / row.sample_ref).read_bytes())
        if row.dataset == "IE2020":
            return as_file("echo.txt", (IE2020_RAW / row.sample_ref).read_bytes())
        if row.dataset == "UORED-VAFCLS":
            return as_file("bearing.mat", (UORED_RAW / row.sample_ref).read_bytes())
        if modality == "audio":
            with zipfile.ZipFile(ZIP_PATH) as z:
                return as_file("clip.wav", z.read(row.sample_ref))
        end = pd.Timestamp(row.window_end)
        table = self.modes.loc[end - pd.Timedelta(hours=47):end].drop(columns=["phase"])
        return as_file("modes.csv", table.to_csv().encode())

    def perceive(self, files, **request):
        return self.assessor.perceive({"files": files, "next_id": 11, **request})

    def rejected(self, pattern: str, files, **request):
        from perception.upload import UploadError
        with self.assertRaisesRegex(UploadError, pattern):
            self.perceive(files, **request)

    def test_uploads_reproduce_the_published_orders(self):
        # Uploads use the detectors trained on all specimens and bearings, the published scores are
        # out of fold, so orders with an impact-echo or bearing source can differ a little.
        for oid, base in self.assessor.base.items():
            if base.defect_type not in ("crack", "equipment_noise"):
                continue
            fan = None
            exact = not any(s in ("impact_echo", "bearing") for s in base.detectors.values())
            if base.defect_type == "equipment_noise":
                fan = self.rows[oid, "audio"].sample_ref.split("_id_")[1][:2]
            [o] = self.perceive([self.sample(oid, m) for m in base.present()], facility=base.facility_id, fan=fan)
            with self.subTest(oid):
                self.assertAlmostEqual(o["record"]["severity"], base.severity, delta=0.011 if exact else 0.05)
                self.assertAlmostEqual(o["record"]["confidence"], base.confidence, delta=0.011 if exact else 0.15)
                if exact:
                    self.assertEqual(o["record"]["need_review"], base.need_review)
                self.assertEqual({m: s["source"] for m, s in o["state"].items()}, base.detectors)
                self.assertEqual(o["record"]["order_id"], "W011")

    def test_different_objects_become_separate_orders(self):
        orders = self.perceive([self.sample("W006", "visual"), self.sample("W005", "audio")], facility="T1", fan="06")
        self.assertEqual([(o["record"]["order_id"], o["record"]["defect_type"]) for o in orders],
                         [("W011", "crack"), ("W012", "equipment_noise")])
        records = [o["record"] for o in orders]
        self.assertEqual(check_schema(records) + check_rules(records), [])
        json.dumps(orders, allow_nan=False)

    def test_added_source_is_fused_and_state_round_trips(self):
        [first] = self.perceive([self.sample("W001", "visual")], facility="B1")
        self.assertTrue(first["record"]["need_review"])
        state = json.loads(json.dumps(first["state"]))
        order = {"order_id": "W011", "facility_id": "B1", "defect_type": "crack", "state": state}
        [second] = self.perceive([self.sample("W001", "vibration")], order=order)
        self.assertTrue(second["updated"])
        self.assertFalse(second["record"]["need_review"])
        order["state"] = json.loads(json.dumps(second["state"]))
        [third] = self.perceive([self.sample("W001", "audio")], order=order)
        self.assertEqual(third["state"]["audio"]["source"], "impact_echo")
        self.assertAlmostEqual(third["record"]["severity"], self.assessor.base["W001"].severity, delta=0.011)

    def test_impact_echo_and_bearing_uploads(self):
        photo, echo, clip, mat = (self.sample("W006", "visual"), self.sample("W006", "audio"),
                                  self.sample("W005", "audio"), self.sample("W005", "vibration"))
        crack, fan = self.perceive([photo, echo, clip, mat], facility="T1", fan="06")
        self.assertEqual(set(crack["state"]), {"visual", "audio"})
        self.assertEqual({m: s["source"] for m, s in fan["state"].items()}, {"audio": "audio", "vibration": "bearing"})
        [alone] = self.perceive([mat], facility="T1")
        self.assertEqual(alone["record"]["defect_type"], "equipment_noise")
        self.assertTrue(alone["record"]["need_review"])

        self.rejected("不能单独新建", [echo], facility="T1")
        self.rejected("只能作为隧道风机", [mat], facility="B1")
        order = {"order_id": "W005", "facility_id": "T1", "defect_type": "equipment_noise", "state": None}
        self.rejected("检测混凝土内部", [echo], order=order)
        self.rejected("敲击回波记录", [photo, as_file("a.txt", b"1 2\n3 4\n")], facility="T1")
        self.rejected("敲击回波记录", [photo, as_file("a.txt", "说明".encode())], facility="T1")
        self.rejected("轴承振动记录", [as_file("a.mat", b"not a table")], facility="T1")
        state = {"visual": {**crack["state"]["visual"], "source": "bearing"}}
        self.rejected("证据不完整", [echo], order={"order_id": "W011", "facility_id": "T1", "defect_type": "crack", "state": state})

    def test_published_order_can_be_updated(self):
        order = {"order_id": "W004", "facility_id": "B2", "defect_type": "crack", "state": None}
        [o] = self.perceive([self.sample("W001", "visual")], order=order)
        self.assertEqual(o["replaced"], ["visual"])
        self.assertGreater(o["record"]["confidence"], 0.9)

    def test_normal_files_are_not_abnormal(self):
        [o] = self.perceive([self.sample("W010", "visual"), self.sample("W010", "vibration")], facility="E1")
        self.assertFalse(o["abnormal"])

    def test_out_of_scope_files_are_rejected(self):
        photo, clip, table = self.sample("W006", "visual"), self.sample("W005", "audio"), self.sample("W001", "vibration")
        fan_order = {"order_id": "W005", "facility_id": "T1", "defect_type": "equipment_noise", "state": None}
        self.rejected("不是同一个对象", [photo], order=fan_order)
        self.rejected("只识别隧道风机", [clip], facility="B1", fan="06")
        self.rejected("不能用于隧道", [photo, table], facility="T1")
        self.rejected("不能单独新建", [table], facility="B1")
        self.rejected("风机编号", [clip], facility="T1")
        self.rejected("一次只能上传一个", [photo, photo], facility="T1")
        self.rejected("哪处设施", [photo])
        self.rejected("没有程度测量值", [photo], order={"order_id": "W050", "facility_id": "T1", "defect_type": "crack"})
        self.rejected("没有程度测量值", [photo], order={"order_id": "W006", "facility_id": "T1", "defect_type": "crack",
                                                   "state": None, "imported": True})

    def test_broken_files_are_rejected(self):
        self.rejected("不支持", [as_file("a.exe", b"x")], facility="T1")
        self.rejected("空文件", [as_file("a.jpg", b"")], facility="T1")
        self.rejected("不是可以读取的图像", [as_file("a.jpg", b"not an image")], facility="T1")
        self.rejected("不是可以读取的 WAV", [as_file("a.wav", b"not a clip")], facility="T1", fan="06")
        self.rejected("8 kHz", [as_file("a.wav", wav(np.zeros(80000), 8000))], facility="T1", fan="06")
        self.rejected("2 声道", [as_file("a.wav", wav(np.zeros((160000, 2)), 16000))], facility="T1", fan="06")
        photo = self.sample("W001", "visual")
        self.rejected("缺少列", [photo, as_file("a.csv", b"timestamp,t_air_c\n2020-01-01,3\n")], facility="B1")
        end = pd.Timestamp("2019-07-15T23:00")
        short = self.modes.loc[end - pd.Timedelta(hours=10):end].to_csv().encode()
        self.rejected("至少 24 小时", [photo, as_file("a.csv", short)], facility="B1")
        frost = self.modes.loc["2019-01-22":"2019-01-23"].assign(t_air_c=-5.0).to_csv().encode()
        self.rejected("霜冻", [photo, as_file("a.csv", frost)], facility="B1")

    def test_large_photo_gets_a_warning(self):
        out = io.BytesIO()
        Image.new("RGB", (1600, 1200), "grey").save(out, "PNG")
        [o] = self.perceive([as_file("wide.png", out.getvalue())], facility="T1")
        self.assertEqual(len(o["warnings"]), 1)

    def test_service_only_answers_its_own_page(self):
        from perception.serve import Server
        server = Server(0, IMAGE_ROOT / self.rows["W006", "visual"].sample_ref, lambda: self.assessor)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"

        def post(headers=None, body=None):
            data = json.dumps(body or {"files": [self.sample("W006", "visual")], "facility": "T1", "next_id": 11}).encode()
            r = urllib.request.Request(url + "/api/perceive", data, {"Content-Type": "application/json", **(headers or {})})
            try:
                with urllib.request.urlopen(r) as reply:
                    return reply.status, json.load(reply)
            except urllib.error.HTTPError as e:
                return e.code, json.load(e)

        try:
            status, body = post({"Origin": url})
            self.assertEqual((status, body["orders"][0]["record"]["order_id"]), (200, "W011"))
            self.assertEqual(post({"Origin": "http://example.com"})[0], 403)
            self.assertEqual(post({"Host": "example.com"})[0], 403)
            self.assertEqual(post({"Content-Type": "text/plain"})[0], 400)
            self.assertEqual(post(body={"files": []}), (400, {"error": "没有收到文件。"}))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
