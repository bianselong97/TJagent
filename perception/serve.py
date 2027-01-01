"""Local service behind the front end in src/ui/web.

Usage (from the repository root):
    python -m perception.serve                       # opens http://127.0.0.1:8765 in the browser
    python -m perception.serve --port 8765 --no-browser
    python -m perception.serve --no-models           # everything except scoring uploads
    python -m perception.serve --page page.html      # serve another single-file page

    GET  /               the front end, one file: src/ui/web/index.html
    GET  /shared/...     files below shared/: work orders, facilities, map, traffic, weather, evidence
    GET  /shared/plan.json  the schedule from tonight on, computed by scheduling/plan.py for each request
    GET  /api/health     {"service": "perception", "models": true or false}
    GET  /api/session    {"session": ...}, the state saved by the page, or null
    POST /api/session    {"session": ...}, replaces the saved state
    POST /api/perceive   {"files": [{"name", "data" (base64)}], "facility", "order", "fan", "next_id"}
                         -> {"orders": [...]} or {"error": "..."}, see perception/upload.py
    GET  /api/llm        {"ready", "kind", "base_url", "model", "has_key"}, never the key
    POST /api/llm        {"kind", "base_url", "model", "key"}, tested before it is saved; {"remove": true} deletes it
    POST /api/llm/models the same settings -> {"models": [...]}
    POST /api/chat       {"text", "context", "results"} -> {"tools", "actions", "reply", "unhandled"}, see perception/llm.py

The server listens on the loopback address only and answers only requests from its own
page. shared/ is never written. The page saves its state, including uploaded recordings
and the figures of uploaded orders, in runtime/session.json, and the settings of the large
language model in runtime/llm.json. git ignores both. Only /api/llm and /api/chat contact
another computer, and only the address entered by the user.

Without the packages or model weights the service still starts, using only the standard
library; scoring uploads is then switched off.
"""

import argparse
import json
import os
import re
import sys
import threading
import traceback
import webbrowser
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from perception import llm
from perception.paths import REPO_ROOT, SHARED_DIR
from scheduling import plan as scheduler

UI_DIR = REPO_ROOT / "src" / "ui" / "web"
SESSION_FILE = REPO_ROOT / "runtime" / "session.json"
POSTS = ("/api/perceive", "/api/session", "/api/llm", "/api/llm/models", "/api/chat")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".json": "application/json; charset=utf-8", ".png": "image/png", ".wav": "audio/wav"}
HOST = "127.0.0.1"
MAX_BODY = 64 * 1024 * 1024


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, reuse would let two servers share the port
    daemon_threads = True
    request_queue_size = 64  # the page sends its requests at once; with the usual 5 some were refused

    def __init__(self, port: int, page: Path, load=None, session: Path = SESSION_FILE):
        super().__init__((HOST, port), Handler)
        self.page, self.assessor, self.session = page, None, session
        self.llm_file = session.with_name("llm.json")
        self.llm = llm.load(self.llm_file)
        self.lock = threading.Lock()  # the models and matplotlib are not thread-safe
        self.loaded = threading.Event()  # the page opens at once, the models follow a few seconds later
        threading.Thread(target=self.load, args=(load,), daemon=True).start()
        self.hosts = {f"{name}:{self.server_address[1]}" for name in (HOST, "localhost")}

    def load(self, load) -> None:
        try:
            self.assessor = load() if load else None
        except Exception:
            traceback.print_exc()
        finally:
            self.loaded.set()


class Handler(BaseHTTPRequestHandler):
    server: Server
    timeout = 60

    def log_message(self, *args):
        pass

    def reply(self, status: int, body: bytes, content_type: str, headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Accept-Ranges", "bytes")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def json(self, status: int, data: dict) -> None:
        self.reply(status, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def allowed(self) -> bool:
        """Reject other websites and rebound host names."""
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in self.server.hosts and \
                (origin is None or origin.removeprefix("http://") in self.server.hosts):
            return True
        self.close_connection = True
        self.json(403, {"error": "只接受本页面的请求。"})
        return False

    def find(self, path: str) -> Path | None:
        """The file behind a url. Only the page and files of shared/ are served."""
        if path in ("/", "/index.html"):
            return self.server.page
        name = path.removeprefix("/shared/")
        if name == path or set(name) & set('\\:\0'):
            return None
        file = (SHARED_DIR / name).resolve()
        return file if file.is_relative_to(SHARED_DIR.resolve()) and file.suffix in TYPES and file.is_file() else None

    def file(self, path: Path) -> None:
        """Send a file, or the requested part of it, which audio players need for seeking."""
        body, total = path.read_bytes(), path.stat().st_size
        part = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if not part or int(part[1]) >= total:
            return self.reply(200, body, TYPES[path.suffix.lower()])
        first, last = int(part[1]), min(int(part[2] or total - 1), total - 1)
        self.reply(206, body[first:last + 1], TYPES[path.suffix.lower()], {"Content-Range": f"bytes {first}-{last}/{total}"})

    def plan(self) -> None:
        """A schedule that breaks a limit is not sent. The page then works out the choices with the user."""
        try:
            plan, late = scheduler.current(date.today())
        except (OSError, ValueError, KeyError) as e:
            print(f"No schedule: {e!r}", flush=True)
            plan = None
        if not plan or late:
            return self.json(404, {"error": "没有满足全部规则的排班。"})
        self.reply(200, json.dumps(plan, ensure_ascii=False).encode("utf-8"), TYPES[".json"])

    def do_GET(self):
        if not self.allowed():
            return
        path = unquote(urlsplit(self.path).path)
        if path == "/api/health":
            self.json(200, {"service": "perception", "models": self.server.assessor is not None,
                            "loading": not self.server.loaded.is_set()})
        elif path == "/api/session":
            try:
                session = json.loads(self.server.session.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                session = None
            self.json(200, {"session": session})
        elif path == "/api/llm":
            self.json(200, llm.public(self.server.llm))
        elif path == "/shared/plan.json":
            self.plan()
        elif file := self.find(path):
            self.file(file)
        else:
            self.json(404, {"error": "没有这个地址。"})

    def save(self, session) -> None:
        file = self.server.session
        file.parent.mkdir(exist_ok=True)
        part = file.with_suffix(".part")
        with self.server.lock:
            part.write_text(json.dumps(session, ensure_ascii=False), encoding="utf-8")
            os.replace(part, file)
        self.json(200, {"saved": True})

    def language_model(self, request: dict) -> None:
        server = self.server
        try:
            if self.path == "/api/chat":
                text, context, results = request.get("text"), request.get("context"), request.get("results", [])
                if not isinstance(text, str) or not text.strip() or not isinstance(context, dict) or not isinstance(results, list):
                    return self.json(400, {"error": "请求格式不正确。"})
                if not server.llm:
                    return self.json(503, {"error": "还没有接入大模型。"})
                return self.json(200, llm.chat(server.llm, text, context, results))
            if self.path == "/api/llm" and request.get("remove") is True:
                server.llm_file.unlink(missing_ok=True)
                server.llm = None
                return self.json(200, llm.public(None))
            settings = llm.check_settings(request, server.llm)
            if self.path == "/api/llm/models":
                return self.json(200, {"models": llm.list_models(settings)})
            llm.test(settings)
            with server.lock:
                llm.save(server.llm_file, settings)
                server.llm = settings
            self.json(200, llm.public(settings))
        except llm.LLMError as e:
            self.json(502, {"error": str(e)})
        except Exception:
            traceback.print_exc()
            self.json(500, {"error": "大模型接口出错，详细原因见服务窗口。"})

    def do_POST(self):
        if not self.allowed():
            return
        length = self.headers.get("Content-Length", "")
        if self.path not in POSTS or self.headers.get_content_type() != "application/json" or not length.isdigit():
            self.close_connection = True
            return self.json(400, {"error": "请求格式不正确。"})
        if int(length) > MAX_BODY:
            self.close_connection = True
            return self.json(413, {"error": "上传的文件太大。"})
        try:
            request = json.loads(self.rfile.read(int(length)))
        except ValueError:
            request = None
        if not isinstance(request, dict):
            return self.json(400, {"error": "请求格式不正确。"})
        if self.path == "/api/session":
            if not isinstance(request.get("session"), dict):
                return self.json(400, {"error": "请求格式不正确。"})
            return self.save(request["session"])
        if self.path != "/api/perceive":
            return self.language_model(request)
        self.server.loaded.wait()
        if self.server.assessor is None:
            return self.json(503, {"error": "这台电脑没有载入识别模型。"})
        from perception.upload import UploadError
        try:
            with self.server.lock:
                orders = self.server.assessor.perceive(request)
        except UploadError as e:
            return self.json(400, {"error": str(e)})
        except ValueError:
            traceback.print_exc()
            return self.json(400, {"error": "文件内容无法处理，详细原因见服务窗口。"})
        except Exception:
            traceback.print_exc()
            return self.json(500, {"error": "识别服务出错，详细原因见服务窗口。"})
        for o in orders:
            r = o["record"]
            print(f"{r['order_id']} {r['facility_id']} {r['defect_type']}: severity {r['severity']:.2f}, "
                  f"confidence {r['confidence']:.2f}", flush=True)
        self.json(200, {"orders": orders})


def load_models():
    """The scorer for uploads, or None when packages, weights or processed data are missing."""
    print("Loading models ...", flush=True)
    try:
        from perception.upload import Assessor
        assessor = Assessor()
        print("Models loaded", flush=True)
        return assessor
    except (ImportError, FileNotFoundError) as e:
        print(f"Models not loaded: {e}\nThe page works, but photos, recordings and vibration tables cannot be scored.\n"
              "See perception/README.md for the setup.", flush=True)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--page", type=Path, default=UI_DIR / "index.html")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-models", action="store_true")
    args = parser.parse_args()
    if not args.page.is_file():
        print(f"Page not found: {args.page}\nPass its location with --page.")
        return 1

    try:
        server = Server(args.port, args.page, None if args.no_models else load_models)
    except OSError as e:
        print(f"Port {args.port} is not available ({e}). Close the other window or pass --port.")
        return 1
    url = f"http://{HOST}:{args.port}"
    print(f"Ready: {url}   (close this window or press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
