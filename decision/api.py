"""FastAPI REST service (with zero-dependency stdlib HTTP fallback) for Huheng Decision Engine.

Start with FastAPI + Uvicorn (when installed):
    uvicorn decision.api:app --host 127.0.0.1 --port 8000 --reload

Or via CLI (automatically uses FastAPI/Uvicorn if available, else stdlib ThreadingHTTPServer):
    python -m decision.cli serve --port 8000
"""

from __future__ import annotations

import json
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from decision import DEFAULT_SHARED_DIR
from decision.engine import DecisionEngine
from decision.models import ConstructionFeedback, FacilityBlock
from decision.validator import validate_plan

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


class APIError(Exception):
    """Typed HTTP error raised by DecisionAPIService."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class DecisionAPIService:
    """Thread-safe controller backing both FastAPI and the stdlib HTTP fallback."""

    def __init__(
        self,
        shared_dir: Path = DEFAULT_SHARED_DIR,
        start_date: date | None = None,
        default_crew: int = 2,
    ) -> None:
        self._lock = threading.RLock()
        self.engine = DecisionEngine(
            start_date=start_date,
            shared_dir=shared_dir,
            default_crew=default_crew,
        )
        self.engine.generate_plan()

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "service": "huheng-decision",
                "fastapi_enabled": HAS_FASTAPI,
                "start_date": self.engine.start_date.isoformat(),
                "feasible": self.engine.last_result.feasible if self.engine.last_result else None,
            }

    def state(self) -> dict[str, Any]:
        with self._lock:
            return self.engine.state_snapshot()

    def get_plan(
        self,
        start_date: str | None = None,
        default_crew: int | None = None,
        preference: str | None = None,
        persist: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            changed = False
            if start_date:
                try:
                    parsed = date.fromisoformat(start_date)
                except ValueError as exc:
                    raise APIError(400, f"Invalid start_date '{start_date}': expected YYYY-MM-DD") from exc
                if parsed != self.engine.start_date:
                    self.engine.start_date = parsed
                    changed = True
            if default_crew is not None and default_crew != self.engine.default_crew:
                if default_crew < 1:
                    raise APIError(400, "default_crew must be >= 1")
                self.engine.default_crew = default_crew
                changed = True
            if preference is not None:
                try:
                    self.engine.weights = self.engine._resolve_weights(preference)
                except ValueError as exc:
                    raise APIError(400, str(exc)) from exc
                changed = True

            if changed or persist or self.engine.last_result is None:
                result = self.engine.generate_plan(persist_to_shared=persist)
            else:
                result = self.engine.last_result
            return result.to_dict()

    def get_shared_plan_array(self) -> list[dict[str, Any]]:
        with self._lock:
            if self.engine.last_result is None:
                self.engine.generate_plan()
            assert self.engine.last_result is not None
            return [item.to_dict() for item in self.engine.last_result.plan]

    def reset(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = payload or {}
        with self._lock:
            start = None
            if data.get("start_date"):
                try:
                    start = date.fromisoformat(str(data["start_date"]))
                except ValueError as exc:
                    raise APIError(400, f"Invalid start_date: {data['start_date']}") from exc
            crew = int(data["default_crew"]) if data.get("default_crew") is not None else None
            return self.engine.reset(start_date=start, default_crew=crew).to_dict()

    def validate(self, payload: dict[str, Any]) -> dict[str, Any]:
        plan_records = payload.get("plan")
        if not isinstance(plan_records, list):
            raise APIError(400, "'plan' must be a JSON array of scheduled items")
        with self._lock:
            report = validate_plan(plan_records, self.engine.scenario)
            return report.to_dict()

    def replan_constraint(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            try:
                add_blocks = [
                    FacilityBlock(
                        facility_id=str(b["facility_id"]),
                        night=int(b["night"]),
                        reason=str(b.get("reason", "")),
                    )
                    for b in (payload.get("add_blocks") or [])
                ]
                remove_blocks = [
                    (str(b["facility_id"]), int(b["night"]))
                    for b in (payload.get("remove_blocks") or [])
                ]
                crew_overrides = (
                    {int(k): int(v) for k, v in payload["crew_overrides"].items()}
                    if payload.get("crew_overrides")
                    else None
                )
                rain_overrides = (
                    {int(k): float(v) for k, v in payload["rain_overrides"].items()}
                    if payload.get("rain_overrides")
                    else None
                )
                result = self.engine.replan_with_constraints(
                    add_blocks=add_blocks or None,
                    remove_blocks=remove_blocks or None,
                    default_crew=(
                        int(payload["default_crew"])
                        if payload.get("default_crew") is not None
                        else None
                    ),
                    crew_overrides=crew_overrides,
                    rain_overrides=rain_overrides,
                    preference=payload.get("preference"),
                    persist_to_shared=bool(payload.get("persist", False)),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise APIError(400, str(exc)) from exc
            return result.to_dict()

    def replan_work_order(self, payload: dict[str, Any]) -> dict[str, Any]:
        wo = payload.get("work_order")
        if not isinstance(wo, dict):
            raise APIError(400, "'work_order' must be an object conforming to work_orders.json")
        with self._lock:
            try:
                crew_overrides = (
                    {int(k): int(v) for k, v in payload["crew_overrides"].items()}
                    if payload.get("crew_overrides")
                    else None
                )
                result = self.engine.replan_with_work_order_update(
                    wo,
                    auto_recover=bool(payload.get("auto_recover", False)),
                    default_crew=(
                        int(payload["default_crew"])
                        if payload.get("default_crew") is not None
                        else None
                    ),
                    crew_overrides=crew_overrides,
                    persist_to_shared=bool(payload.get("persist", False)),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise APIError(400, str(exc)) from exc
            return result.to_dict()

    def replan_feedback(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            try:
                fb = ConstructionFeedback(
                    order_id=str(payload["order_id"]),
                    visit=int(payload.get("visit", 1)),
                    residual_severity=float(payload["residual_severity"]),
                    completed_night=(
                        int(payload["completed_night"])
                        if payload.get("completed_night") is not None
                        else None
                    ),
                    note=str(payload.get("note", "")),
                )
                crew_overrides = (
                    {int(k): int(v) for k, v in payload["crew_overrides"].items()}
                    if payload.get("crew_overrides")
                    else None
                )
                result = self.engine.replan_with_feedback(
                    fb,
                    auto_recover=bool(payload.get("auto_recover", False)),
                    default_crew=(
                        int(payload["default_crew"])
                        if payload.get("default_crew") is not None
                        else None
                    ),
                    crew_overrides=crew_overrides,
                    persist_to_shared=bool(payload.get("persist", False)),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise APIError(400, str(exc)) from exc
            return result.to_dict()

    def explain_order(self, order_id: str) -> dict[str, Any]:
        with self._lock:
            try:
                return self.engine.explain_order(order_id)
            except KeyError as exc:
                raise APIError(404, str(exc)) from exc

    def reviews(self) -> list[dict[str, Any]]:
        with self._lock:
            return self.engine.get_reviews()

    def region_conflicts(self) -> dict[str, Any]:
        with self._lock:
            return self.engine.get_spatial_report()

    def analysis_postponement(self) -> list[dict[str, Any]]:
        with self._lock:
            return self.engine.analyze_postponement()

    def analysis_contingencies(self) -> list[dict[str, Any]]:
        with self._lock:
            return self.engine.analyze_contingencies()

    def analysis_preferences(self) -> list[dict[str, Any]]:
        with self._lock:
            return self.engine.compare_preferences()


# ---------------------------------------------------------------------------
# FastAPI Application Factory (active when fastapi & pydantic are installed)
# ---------------------------------------------------------------------------
if HAS_FASTAPI:

    class BlockSpec(BaseModel):
        facility_id: str = Field(..., examples=["B1"])
        night: int = Field(..., ge=0, le=6, examples=[1])
        reason: str = Field("", examples=["周五晚南浦大桥不能封道"])

    class PlanRequest(BaseModel):
        start_date: str | None = Field(None, examples=["2026-12-24"])
        default_crew: int | None = Field(None, ge=1, examples=[2])
        preference: str | None = Field(None, examples=["balanced"])
        persist: bool = False

    class ResetRequest(BaseModel):
        start_date: str | None = None
        default_crew: int | None = Field(None, ge=1)

    class ValidateRequest(BaseModel):
        plan: list[dict[str, Any]]

    class ConstraintReplanRequest(BaseModel):
        add_blocks: list[BlockSpec] = Field(default_factory=list)
        remove_blocks: list[BlockSpec] = Field(default_factory=list)
        default_crew: int | None = Field(None, ge=1)
        crew_overrides: dict[int, int] | None = None
        rain_overrides: dict[int, float] | None = None
        preference: str | None = None
        persist: bool = False

    class WorkOrderReplanRequest(BaseModel):
        work_order: dict[str, Any]
        auto_recover: bool = False
        default_crew: int | None = Field(None, ge=1)
        crew_overrides: dict[int, int] | None = None
        persist: bool = False

    class FeedbackReplanRequest(BaseModel):
        order_id: str = Field(..., examples=["W008"])
        visit: int = Field(1, ge=1)
        residual_severity: float = Field(..., ge=0.0, le=1.0, examples=[0.85])
        completed_night: int | None = Field(None, ge=0, le=6)
        note: str = Field("", examples=["W008 没修好，还是高风险"])
        auto_recover: bool = False
        default_crew: int | None = Field(None, ge=1)
        crew_overrides: dict[int, int] | None = None
        persist: bool = False


def create_app(
    shared_dir: Path = DEFAULT_SHARED_DIR,
    start_date: date | None = None,
    default_crew: int = 2,
):
    """Create a FastAPI app instance. Raises RuntimeError if FastAPI is not installed."""
    if not HAS_FASTAPI:
        raise RuntimeError(
            "FastAPI is not installed. Install with `pip install fastapi uvicorn` "
            "or use `create_stdlib_server()` / `python -m decision.cli serve`."
        )

    service = DecisionAPIService(
        shared_dir=shared_dir, start_date=start_date, default_crew=default_crew
    )
    fastapi_app = FastAPI(
        title="沪衡 · 跨设施养护窗口协同决策 API",
        version="1.0.0",
        description="提供 7 晚最优排班求解、三类动态重排（加约束/新数据/施工反馈）、规则校验、解释与决策分析。",
    )
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    fastapi_app.state.decision_service = service

    def _call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @fastapi_app.get("/health")
    def health():
        return _call(service.health)

    @fastapi_app.get("/state")
    def state():
        return _call(service.state)

    @fastapi_app.get("/plan")
    def get_plan(
        start_date_q: str | None = Query(None, alias="start_date"),
        crew: int | None = Query(None, ge=1),
        preference: str | None = Query(None),
    ):
        return _call(service.get_plan, start_date_q, crew, preference, False)

    @fastapi_app.get("/shared/plan.json")
    def shared_plan_json():
        return _call(service.get_shared_plan_array)

    @fastapi_app.post("/plan")
    def post_plan(req: PlanRequest):
        return _call(service.get_plan, req.start_date, req.default_crew, req.preference, req.persist)

    @fastapi_app.post("/reset")
    def post_reset(req: ResetRequest):
        return _call(service.reset, req.model_dump())

    @fastapi_app.post("/validate")
    def post_validate(req: ValidateRequest):
        return _call(service.validate, req.model_dump())

    @fastapi_app.post("/replan/constraint")
    def post_replan_constraint(req: ConstraintReplanRequest):
        return _call(service.replan_constraint, req.model_dump())

    @fastapi_app.post("/replan/work-order")
    def post_replan_work_order(req: WorkOrderReplanRequest):
        return _call(service.replan_work_order, req.model_dump())

    @fastapi_app.post("/replan/feedback")
    def post_replan_feedback(req: FeedbackReplanRequest):
        return _call(service.replan_feedback, req.model_dump())

    @fastapi_app.get("/orders/{order_id}/explain")
    def get_order_explain(order_id: str):
        return _call(service.explain_order, order_id)

    @fastapi_app.get("/reviews")
    def get_reviews():
        return _call(service.reviews)

    @fastapi_app.get("/region/conflicts")
    def get_region_conflicts():
        return _call(service.region_conflicts)

    @fastapi_app.get("/analysis/postponement")
    def get_postponement():
        return _call(service.analysis_postponement)

    @fastapi_app.get("/analysis/contingencies")
    def get_contingencies():
        return _call(service.analysis_contingencies)

    @fastapi_app.get("/analysis/preferences")
    def get_preferences():
        return _call(service.analysis_preferences)

    return fastapi_app


# Default ASGI app exported when FastAPI is available (`uvicorn decision.api:app`)
app = create_app() if HAS_FASTAPI else None


# ---------------------------------------------------------------------------
# Zero-Dependency Stdlib HTTP Fallback Server (exact same REST routes)
# ---------------------------------------------------------------------------
def create_stdlib_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    shared_dir: Path = DEFAULT_SHARED_DIR,
    start_date: date | None = None,
    default_crew: int = 2,
) -> ThreadingHTTPServer:
    """Create a zero-dependency HTTP server mirroring all FastAPI routes."""
    service = DecisionAPIService(
        shared_dir=shared_dir, start_date=start_date, default_crew=default_crew
    )

    class StdlibDecisionHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, status: int, data: Any) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            length = int(raw_len) if raw_len.isdigit() else 0
            if length == 0:
                return {}
            try:
                parsed = json.loads(self.rfile.read(length).decode("utf-8"))
            except ValueError as exc:
                raise APIError(400, "Invalid JSON request body") from exc
            if not isinstance(parsed, dict):
                raise APIError(400, "JSON body must be an object")
            return parsed

        def do_OPTIONS(self) -> None:
            self._send_json(200, {"ok": True})

        def do_GET(self) -> None:
            split = urlsplit(self.path)
            path = unquote(split.path)
            qs = parse_qs(split.query)
            try:
                if path == "/health":
                    self._send_json(200, service.health())
                elif path == "/state":
                    self._send_json(200, service.state())
                elif path == "/plan":
                    s_date = qs.get("start_date", [None])[0]
                    crew_raw = qs.get("crew", [None])[0]
                    crew_val = int(crew_raw) if crew_raw is not None else None
                    pref = qs.get("preference", [None])[0]
                    self._send_json(200, service.get_plan(s_date, crew_val, pref, False))
                elif path == "/shared/plan.json":
                    self._send_json(200, service.get_shared_plan_array())
                elif path == "/reviews":
                    self._send_json(200, service.reviews())
                elif path == "/region/conflicts":
                    self._send_json(200, service.region_conflicts())
                elif path == "/analysis/postponement":
                    self._send_json(200, service.analysis_postponement())
                elif path == "/analysis/contingencies":
                    self._send_json(200, service.analysis_contingencies())
                elif path == "/analysis/preferences":
                    self._send_json(200, service.analysis_preferences())
                elif path.startswith("/orders/") and path.endswith("/explain"):
                    oid = path[len("/orders/") : -len("/explain")].strip("/")
                    self._send_json(200, service.explain_order(oid))
                else:
                    self._send_json(404, {"detail": f"Not found: {path}"})
            except APIError as exc:
                self._send_json(exc.status_code, {"detail": exc.detail})
            except ValueError as exc:
                self._send_json(400, {"detail": str(exc)})

        def do_POST(self) -> None:
            path = unquote(urlsplit(self.path).path)
            try:
                payload = self._read_json_body()
                if path == "/plan":
                    self._send_json(
                        200,
                        service.get_plan(
                            payload.get("start_date"),
                            payload.get("default_crew"),
                            payload.get("preference"),
                            bool(payload.get("persist", False)),
                        ),
                    )
                elif path == "/reset":
                    self._send_json(200, service.reset(payload))
                elif path == "/validate":
                    self._send_json(200, service.validate(payload))
                elif path == "/replan/constraint":
                    self._send_json(200, service.replan_constraint(payload))
                elif path == "/replan/work-order":
                    self._send_json(200, service.replan_work_order(payload))
                elif path == "/replan/feedback":
                    self._send_json(200, service.replan_feedback(payload))
                else:
                    self._send_json(404, {"detail": f"Not found: {path}"})
            except APIError as exc:
                self._send_json(exc.status_code, {"detail": exc.detail})

    server = ThreadingHTTPServer((host, port), StdlibDecisionHandler)
    server.daemon_threads = True
    return server


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    shared_dir: Path = DEFAULT_SHARED_DIR,
    start_date: date | None = None,
    default_crew: int = 2,
) -> None:
    """Start the HTTP API using FastAPI+Uvicorn when installed, else stdlib fallback."""
    if HAS_FASTAPI:
        try:
            import uvicorn

            fastapi_app = create_app(
                shared_dir=shared_dir, start_date=start_date, default_crew=default_crew
            )
            print(f"Starting FastAPI Decision Server on http://{host}:{port} (docs: /docs)")
            uvicorn.run(fastapi_app, host=host, port=port)
            return
        except ImportError:
            pass

    server = create_stdlib_server(
        host=host,
        port=port,
        shared_dir=shared_dir,
        start_date=start_date,
        default_crew=default_crew,
    )
    print(
        f"Starting Huheng Decision HTTP Server (stdlib fallback) on http://{host}:{port}\n"
        f"Tip: Install optional packages (`pip install -r requirements.txt`) to enable FastAPI Swagger UI."
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
