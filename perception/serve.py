"""Local service behind the demo page: scores uploaded files with the trained models.

Usage (from the repository root):
    python -m perception.serve                       # opens http://127.0.0.1:8765 in the browser
    python -m perception.serve --page path/to/page.html --port 8765 --no-browser

    GET  /               the demo page
    GET  /api/health     {"service": "perception"}
    POST /api/perceive   {"files": [{"name", "data" (base64)}], "facility", "order", "fan", "next_id"}
                         -> {"orders": [...]} or {"error": "..."}, see perception/upload.py

The server listens on the loopback address only and answers only requests from its own
page. Uploaded files are processed in memory and are not stored; figures are drawn in a
temporary folder that is removed after each request.
"""

import argparse
import json
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from perception.paths import REPO_ROOT

DEFAULT_PAGE = REPO_ROOT.parent / "智能体对话演示.html"
HOST = "127.0.0.1"
MAX_BODY = 64 * 1024 * 1024


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, reuse would let two servers share the port
    daemon_threads = True

    def __init__(self, port: int, page: Path, assessor):
        super().__init__((HOST, port), Handler)
        self.page, self.assessor = page, assessor
        self.lock = threading.Lock()  # the models and matplotlib are not thread-safe
        self.hosts = {f"{name}:{self.server_address[1]}" for name in (HOST, "localhost")}


class Handler(BaseHTTPRequestHandler):
    server: Server
    timeout = 60

    def log_message(self, *args):
        pass

    def reply(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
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

    def do_GET(self):
        if not self.allowed():
            return
        if self.path == "/api/health":
            self.json(200, {"service": "perception"})
        elif self.path in ("/", "/index.html"):
            self.reply(200, self.server.page.read_bytes(), "text/html; charset=utf-8")
        else:
            self.json(404, {"error": "没有这个地址。"})

    def do_POST(self):
        from perception.upload import UploadError

        if not self.allowed():
            return
        length = self.headers.get("Content-Length", "")
        if self.path != "/api/perceive" or self.headers.get_content_type() != "application/json" or not length.isdigit():
            self.close_connection = True
            return self.json(400, {"error": "请求格式不正确。"})
        if int(length) > MAX_BODY:
            self.close_connection = True
            return self.json(413, {"error": "上传的文件太大。"})
        try:
            request = json.loads(self.rfile.read(int(length)))
            if not isinstance(request, dict):
                raise UploadError("请求格式不正确。")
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--page", type=Path, default=DEFAULT_PAGE)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not args.page.is_file():
        print(f"Page not found: {args.page}\nPass its location with --page.")
        return 1

    print("Loading models ...", flush=True)
    from perception.upload import Assessor
    assessor = Assessor()
    try:
        server = Server(args.port, args.page, assessor)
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
