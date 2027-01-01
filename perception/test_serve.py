"""Tests of the local service. No models or datasets needed."""

import http.client
import json
import tempfile
import threading
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from perception.paths import SHARED_DIR
from perception.serve import HOST, UI_DIR, Server
from scheduling import plan as scheduler


class ServeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.session = Path(folder.name) / "runtime" / "session.json"
        self.server = Server(0, UI_DIR / "index.html", session=self.session)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def ask(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection(HOST, self.port, timeout=10)
        self.addCleanup(c.close)
        c.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
        r = c.getresponse()
        return r.status, r.read(), r

    def post(self, path, data, **headers):
        return self.ask("POST", path, json.dumps(data), Content_Type="application/json", **headers)

    def test_page_and_shared_files(self):
        for path in ("/", "/index.html", "/shared/work_orders.json", "/shared/facilities.json",
                     "/shared/evidence/index.html"):
            self.assertEqual(self.ask("GET", path)[0], 200, path)
        for order in json.loads((SHARED_DIR / "work_orders.json").read_text(encoding="utf-8")):
            for e in filter(None, order["evidence"].values()):
                self.assertEqual(self.ask("GET", "/shared/" + e["figure"])[0], 200, e["figure"])

    def test_schedule_starts_tonight(self):
        status, body, _ = self.ask("GET", "/shared/plan.json")
        self.assertEqual(status, 200)
        self.assertEqual(scheduler.check(json.loads(body), scheduler.read_case(date.today())), [])

    def test_schedule_that_breaks_a_limit_is_not_sent(self):
        with patch.object(scheduler, "current", return_value=([{"order_id": "W001"}], ["W001"])):
            self.assertEqual(self.ask("GET", "/shared/plan.json")[0], 404)

    def test_files_outside_are_not_served(self):
        for path in ("/shared/../perception/paths.py", "/shared/%2e%2e/%2e%2e/x.json", "/shared/..%5c..%5cx.json", "/C:/Windows/win.ini",
                     "/../app.py", "/shared/README.md", "/shared/", "/runtime/session.json", "/shared/none.json", "//host/x.json"):
            self.assertEqual(self.ask("GET", path)[0], 404, path)

    def test_part_of_a_recording(self):
        path = "/shared/evidence/W005/audio.wav"
        whole = self.ask("GET", path)[1]
        status, body, r = self.ask("GET", path, Range="bytes=100-199")
        self.assertEqual((status, body), (206, whole[100:200]))
        self.assertEqual(r.getheader("Content-Range"), f"bytes 100-199/{len(whole)}")
        self.assertEqual(self.ask("GET", path, Range="bytes=100-")[1], whole[100:])

    def test_session_is_kept(self):
        self.assertEqual(json.loads(self.ask("GET", "/api/session")[1]), {"session": None})
        state = {"start": "2026-12-21", "note": "已复核"}
        self.assertEqual(self.post("/api/session", {"session": state})[0], 200)
        self.assertEqual(json.loads(self.ask("GET", "/api/session")[1]), {"session": state})
        for bad in ({"session": None}, {}, [1]):
            self.assertEqual(self.post("/api/session", bad)[0], 400)
        self.session.write_text("{broken", encoding="utf-8")
        self.assertEqual(json.loads(self.ask("GET", "/api/session")[1]), {"session": None})

    def test_other_websites_are_refused(self):
        self.assertEqual(self.ask("GET", "/api/session", Host="evil.example")[0], 403)
        self.assertEqual(self.post("/api/session", {"session": {}}, Origin="http://evil.example")[0], 403)
        self.assertFalse(self.session.exists())

    def test_page_opens_before_the_models(self):
        go, session = threading.Event(), self.session.with_name("second.json")
        server = Server(0, UI_DIR / "index.html", lambda: go.wait(10) and object(), session)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.port = server.server_address[1]
        health = lambda: json.loads(self.ask("GET", "/api/health")[1])
        self.assertEqual(self.ask("GET", "/")[0], 200)
        self.assertEqual((health()["models"], health()["loading"]), (False, True))
        go.set()
        self.assertTrue(server.loaded.wait(10))
        self.assertEqual((health()["models"], health()["loading"]), (True, False))

    def test_without_models(self):
        self.assertFalse(json.loads(self.ask("GET", "/api/health")[1])["models"])
        status, body, _ = self.post("/api/perceive", {"files": []})
        self.assertEqual(status, 503)
        self.assertIn("没有载入识别模型", json.loads(body)["error"])


if __name__ == "__main__":
    unittest.main()
