"""Tests of the large language model interface against a fake service. No network, key or models needed."""

import http.client
import json
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from perception import llm
from perception.serve import HOST, UI_DIR, Server

KEY = "sk-test-0123456789"
GOOD = {"tools": [], "actions": [], "reply": "可以。", "unhandled": ""}


class FakeService(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data, **headers):
        body = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.server.seen.append((self.path, dict(self.headers), None))
        self.reply(200, {"data": [{"id": "model-b"}, {"id": "model-a"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, dict(self.headers), body))
        self.server.answer(self, body)


def says(text, finish="stop"):
    return lambda h, body: h.reply(200, {"choices": [{"message": {"content": text}, "finish_reason": finish}]})


class LLMTest(unittest.TestCase):
    def setUp(self):
        self.fake = ThreadingHTTPServer((HOST, 0), FakeService)
        self.fake.seen, self.fake.answer = [], says(json.dumps(GOOD))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "runtime" / "llm.json"
        self.server = self.start()
        for s in (self.fake, self.server):
            threading.Thread(target=s.serve_forever, daemon=True).start()
            self.addCleanup(s.server_close)
            self.addCleanup(s.shutdown)
        self.settings = {"kind": "openai", "base_url": f"http://{HOST}:{self.fake.server_address[1]}/v1", "model": "model-a", "key": KEY}

    def start(self):
        return Server(0, UI_DIR / "index.html", session=self.file.with_name("session.json"))

    def ask(self, method, path, data=None, **headers):
        c = http.client.HTTPConnection(HOST, self.server.server_address[1], timeout=20)
        self.addCleanup(c.close)
        c.request(method, path, None if data is None else json.dumps(data), {"Content-Type": "application/json", **headers})
        r = c.getresponse()
        return r.status, r.read().decode("utf-8")

    def error(self, path, data):
        status, body = self.ask("POST", path, data)
        self.assertNotEqual(status, 200)
        self.assertNotIn(KEY, body)
        return json.loads(body)["error"]

    def test_settings_are_tested_saved_and_removed(self):
        self.assertEqual(json.loads(self.ask("GET", "/api/llm")[1]), {"ready": False})
        self.assertIn("还没有接入", self.error("/api/chat", {"text": "你好", "context": {}}))
        status, body = self.ask("POST", "/api/llm", self.settings)
        self.assertEqual(status, 200)
        self.assertNotIn(KEY, body + self.ask("GET", "/api/llm")[1])
        self.assertEqual(self.fake.seen[-1][1]["Authorization"], "Bearer " + KEY)
        other = self.start()
        self.addCleanup(other.server_close)
        self.assertEqual(other.llm, self.settings)
        self.assertEqual(self.ask("GET", "/runtime/llm.json")[0], 404)
        self.assertEqual(json.loads(self.ask("POST", "/api/llm", {"remove": True})[1]), {"ready": False})
        self.assertFalse(self.file.exists())

    def test_failed_test_is_not_saved(self):
        self.fake.answer = lambda h, body: h.reply(401, {"error": {"message": f"bad key {KEY}"}})
        self.assertIn("密钥无效", self.error("/api/llm", self.settings))
        self.assertFalse(self.file.exists())

    def test_saved_key_stays_with_its_address(self):
        self.ask("POST", "/api/llm", self.settings)
        self.assertEqual(self.ask("POST", "/api/llm", {**self.settings, "key": "", "model": "model-b"})[0], 200)
        self.assertEqual(self.server.llm["key"], KEY)
        self.assertIn("请填写密钥", self.error("/api/llm", {**self.settings, "key": "", "base_url": "https://other.example/v1"}))

    def test_addresses(self):
        for url in ("", "api.example.com", "ftp://example.com", "https://user:pw@example.com", "https://example.com/?a=1", "http://example.com/v1", "https://example.com:x"):
            with self.assertRaises(llm.LLMError, msg=url):
                llm.check_settings({**self.settings, "base_url": url}, None)
        for url in ("https://example.com/v1/", "https://example.com/v1/chat/completions"):
            self.assertEqual(llm.check_settings({**self.settings, "base_url": url}, None)["base_url"], "https://example.com/v1")

    def test_redirect_is_not_followed(self):
        self.fake.answer = lambda h, body: h.reply(302, b"", Location=self.settings["base_url"] + "/elsewhere")
        self.error("/api/llm", self.settings)
        self.assertEqual([path for path, *_ in self.fake.seen], ["/v1/chat/completions"])

    def test_chat(self):
        self.ask("POST", "/api/llm", self.settings)
        want = {"tools": [], "actions": [{"type": "list_review"}], "reply": "", "unhandled": "x"}
        for text in (json.dumps(want), "```json\n" + json.dumps(want) + "\n```", "<think>{不是答案}</think>" + json.dumps(want)):
            self.fake.answer = says(text)
            status, body = self.ask("POST", "/api/chat", {"text": "列出待复核", "context": {"today": "2026-12-24"}})
            self.assertEqual((status, json.loads(body)), (200, want))
        sent = self.fake.seen[-1][2]
        self.assertEqual(sent["model"], "model-a")
        self.assertIn("2026-12-24", sent["messages"][1]["content"])
        self.assertNotIn("工具结果", sent["messages"][1]["content"])

    def test_tools_and_their_results(self):
        """The model asks for a tool; the next request carries the result."""
        self.ask("POST", "/api/llm", self.settings)
        tool = {"name": "get_weather", "city": "上海"}
        self.fake.answer = says(json.dumps({"tools": [tool]}))       # the other fields may be left out
        body = json.loads(self.ask("POST", "/api/chat", {"text": "查天气", "context": {}})[1])
        self.assertEqual(body, {**GOOD, "tools": [tool], "reply": ""})
        self.fake.answer = says(json.dumps(GOOD))
        self.assertEqual(self.ask("POST", "/api/chat", {"text": "查天气", "context": {}, "results": [{"tool": tool, "result": {"night": "周日", "max_rain_mm_h": 3.7}}]})[0], 200)
        self.assertIn("3.7", self.fake.seen[-1][2]["messages"][1]["content"])
        self.assertEqual(self.ask("POST", "/api/chat", {"text": "查天气", "context": {}, "results": "x"})[0], 400)

    def test_schema_is_strict(self):
        """Structured outputs need every object closed and every field required."""
        def walk(node):
            if node.get("type") == "object":
                self.assertEqual((node["additionalProperties"], node["required"]), (False, list(node["properties"])))
            for child in [*node.get("properties", {}).values(), *([node["items"]] if "items" in node else [])]:
                walk(child)
        walk(llm.SCHEMA)

    def test_prompt_and_page_know_every_name(self):
        """Each tool, topic, preference and action of the schema is explained to the model and handled by the page."""
        page = (Path(__file__).resolve().parents[1] / "src/ui/web/index.html").read_text(encoding="utf-8")
        tool, action = llm.TOOL["properties"], llm.ACTION["properties"]
        for name in tool["name"]["enum"]:
            self.assertIn(f'"{name}"', llm.SYSTEM)
            self.assertIn(f"async {name}(", page)
        for name in action["type"]["enum"]:
            self.assertIn(f"- {name}：", llm.SYSTEM)
            self.assertIn(f'case "{name}":', page)
        for name in tool["topic"]["enum"][4:] + action["preference"]["enum"][1:]:
            self.assertIn(name, llm.SYSTEM)
            self.assertIn(f"  {name}: {{name:" if name != "balanced" and name != "early" else f"{name}: {{name:", page)

    def test_bad_replies(self):
        self.ask("POST", "/api/llm", self.settings)
        chat = {"text": "你好", "context": {}}
        for answer, message in ((says("你好"), "约定格式"), (says('{"actions": 1}'), "约定格式"), (says('{"tools": ["x"]}'), "约定格式"), (says('{"x": 1}'), "约定格式"), (says("{", "length"), "截断"),
                                (lambda h, b: h.reply(200, {"x": 1}), "约定"), (lambda h, b: h.reply(200, b"<html>"), "不是 JSON"),
                                (lambda h, b: h.reply(429, {}), "额度"), (lambda h, b: h.reply(500, b"oops"), "稍后再试")):
            self.fake.answer = answer
            self.assertIn(message, self.error("/api/chat", chat))
        for bad in ({"text": "", "context": {}}, {"text": "你好"}):
            self.assertEqual(self.ask("POST", "/api/chat", bad)[0], 400)

    def test_model_without_json_mode(self):
        self.fake.answer = lambda h, body: h.reply(400, {"error": "response_format"}) if "response_format" in body else says(json.dumps(GOOD))(h, body)
        self.assertEqual(self.ask("POST", "/api/llm", self.settings)[0], 200)

    def test_no_answer(self):
        self.fake.answer = lambda h, body: threading.Event().wait(1)
        with mock.patch.object(llm, "TIMEOUT", 0.2):
            self.assertIn("没有响应", self.error("/api/llm", self.settings))
        self.assertIn("连接不上", self.error("/api/llm", {**self.settings, "base_url": f"http://{HOST}:9/v1"}))

    def test_model_list(self):
        self.assertEqual(json.loads(self.ask("POST", "/api/llm/models", self.settings)[1]), {"models": ["model-a", "model-b"]})

    def test_other_websites_are_refused(self):
        for path in ("/api/llm", "/api/llm/models", "/api/chat"):
            self.assertEqual(self.ask("POST", path, self.settings, Origin="http://evil.example")[0], 403)
        self.assertEqual(self.fake.seen, [])

    def test_claude(self):
        """The request built for the official SDK, with the SDK replaced by a stand-in."""
        calls, reason = [], ["end_turn"]
        sdk = types.ModuleType("anthropic")
        sdk.AnthropicError = type("AnthropicError", (Exception,), {})
        sdk.APIStatusError = type("APIStatusError", (sdk.AnthropicError,), {"status_code": 401, "message": "invalid x-api-key"})
        sdk.APIConnectionError = type("APIConnectionError", (sdk.AnthropicError,), {})
        sdk.APITimeoutError = type("APITimeoutError", (sdk.APIConnectionError,), {})

        def create(**request):
            calls.append(request)
            if isinstance(reason[0], Exception):
                raise reason[0]
            return types.SimpleNamespace(stop_reason=reason[0], content=[types.SimpleNamespace(type="thinking"), types.SimpleNamespace(type="text", text=json.dumps(GOOD))])
        sdk.Anthropic = lambda **options: types.SimpleNamespace(beta=types.SimpleNamespace(messages=types.SimpleNamespace(create=create)))
        settings = {"kind": "claude", "base_url": "https://api.anthropic.com", "model": "claude-opus-5-6", "key": ""}
        with mock.patch.dict(sys.modules, {"anthropic": sdk}):
            self.assertEqual(llm.chat(settings, "你好", {}), GOOD)
            self.assertEqual((calls[0]["fallbacks"], calls[0]["output_config"]["effort"]), ("default", "low"))
            for r, message in (("refusal", "拒绝"), ("schema_enforcement_failed", "没有给出可用"), (sdk.APIStatusError(), "密钥无效"),
                               (sdk.APITimeoutError(), "没有响应"), (sdk.AnthropicError(), "请填写密钥")):
                reason[0] = r
                with self.assertRaisesRegex(llm.LLMError, message):
                    llm.chat(settings, "你好", {})
        with mock.patch.dict(sys.modules, {"anthropic": None}), self.assertRaisesRegex(llm.LLMError, "pip install anthropic"):
            llm.chat(settings, "你好", {})


if __name__ == "__main__":
    unittest.main()
