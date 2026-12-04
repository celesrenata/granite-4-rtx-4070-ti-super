"""HTTP API of the Granite 4.2 8B engine.

Dependency-light by design: only the Python standard library
(http.server, json, time). The engine library is not loaded at import
time; the optional .so is probed per request when the status endpoint asks
for it.

Inference is gate-driven: the server loads a passing parity-gate artifact
(`scripts/parity_gate.py --gate-out <path>`; default `.gt/parity_gate.json`)
at startup and only then serves completions. Without it, the endpoints
stay in the Phase-0 state.

Endpoints (OpenAI-compatible; /v1 paths also work without the /v1
prefix, so clients may set base_url to either host form):
    GET  /health                 -> {"status": "ok", "inference": "available|unavailable"}
    GET  /metrics                -> engine status (status code, device, message)
    GET  /v1/models, /models     -> model list, status "available" after a passing gate
    GET  /v1/models/<id>         -> single model card (404 model_not_found on
         /models/<id>             an unknown id)
    POST /v1/chat/completions    -> 400 on invalid request; 200 with a completion
         /chat/completions         when the gate has passed, else 501
                                     (inference has not been enabled)

The 501 body carries the same error shape OpenAI clients expect, so a
frontend that tolerates HTTP errors will surface the reason cleanly.
"""

from __future__ import annotations

import json
from typing import Any
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from frontend.config import (
    EXPECTED,
    MODEL_ID,
    GPU_TARGET,
    ModelConfig,
    architecture_dict,
    validate,
)

API_VERSION = "v1"
SERVER_NAME = "granite4-rtx-scaffold"

# The serving backend (Phase 3). Set at startup from the parity-gate artifact
# when it has passed; None means "gate has not passed" and the endpoints stay
# in the Phase-0 state (inference unavailable, 501 on chat).
_SERVING_ENGINE = None  # engine_service.EngineService | None



class ApiError(Exception):
    """A rejected request (4xx) or server condition (5xx), with an error body."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message

    def to_body(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": "invalid_request_error" if self.status == 400 else "server_error",
                "code": self.code,
            }
        }


def _not_found() -> ApiError:
    return ApiError(404, "not_found", "unknown route")


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

def health_payload() -> dict[str, Any]:
    payload = {
        "status": "ok",
        "inference": "available" if _SERVING_ENGINE is not None else "unavailable",
        "model": MODEL_ID,
        "gpu_target": GPU_TARGET,
        "version": API_VERSION,
    }
    if _SERVING_ENGINE is not None:
        ok, reason = _SERVING_ENGINE.health()
        if not ok:  # the gate passed but the engine is dead or refused to start
            payload.update(status="error", inference="unavailable", reason=reason)
        elif _SERVING_ENGINE.parking_enabled():  # a busy queue never turns health red
            parking = _SERVING_ENGINE.parking_payload()
            stats = parking["kv_parking"]
            payload["kv_parking"] = {
                "enabled": True,
                "parked_pages": stats.get("parked_pages", 0),
                "host_used_mib": stats.get("host_used_mib", 0),
                "waiting": parking["queue"]["waiting"],
            }
    return payload


# ---------------------------------------------------------------------------
# /metrics
# ---------------------------------------------------------------------------

def _engine_status() -> dict[str, Any]:
    """Probe the optional engine library via ctypes.

    Returns {"present": bool, "status": ..., "cuda_device_present": ...}.
    The library is optional in Phase 0: a missing .so is a normal state,
    not an error.
    """
    from frontend import engine_bridge

    lib = engine_bridge.load()
    if lib is None:
        return {"present": False, "status": "unavailable", "cuda_device_present": False}
    try:
        return engine_bridge.status(lib)
    except Exception as exc:  # malformed ABI, broken build, ...
        return {
            "present": True,
            "status": "unavailable",
            "cuda_device_present": False,
            "message": f"engine status probe failed: {exc.__class__.__name__}",
        }


def _context_fields() -> dict[str, int]:
    """The per-request context window actually served (GRANITE4_MAX_CONTEXT, as
    the running engine was started with), next to the checkpoint's native one.
    `context_length` and `max_model_len` (vLLM's name) carry the served window
    for routers such as OmniRoute; `architecture.max_context_length` stays the
    checkpoint constant."""
    from frontend import engine_service

    served = engine_service.SERVE_MAX_CONTEXT
    return {
        "max_model_len": served,
        "context_length": served,
        "native_context_length": EXPECTED.max_context_length,
    }


def metrics_payload() -> dict[str, Any]:
    payload = {
        "model": MODEL_ID,
        "gpu_target": GPU_TARGET,
        **_context_fields(),
        "architecture": architecture_dict(),
        "inference": "available" if _SERVING_ENGINE is not None else "unavailable",
        "engine": _engine_status(),
    }
    if _SERVING_ENGINE is not None and _SERVING_ENGINE.parking_enabled():
        payload.update(_SERVING_ENGINE.parking_payload())
    return payload


# ---------------------------------------------------------------------------
# /v1/models
# ---------------------------------------------------------------------------

def _model_card() -> dict[str, Any]:
    return {
        "id": MODEL_ID,
        "object": "model",
        "created": 0,
        "owned_by": "ibm",
        "status": "available" if _SERVING_ENGINE is not None else "unavailable",
        **_context_fields(),
        "architecture": architecture_dict(),
    }


def models_payload() -> dict[str, Any]:
    return {"object": "list", "data": [_model_card()]}


def single_model_payload(model: str) -> dict[str, Any] | None:
    """OpenAI's GET /v1/models/{model} shape, or None for an unknown id."""
    if model != MODEL_ID:
        return None
    card = _model_card()
    card.pop("architecture")  # OpenAI's retrieval response is the bare card
    return card


# ---------------------------------------------------------------------------
# POST /v1/chat/completions
# ---------------------------------------------------------------------------

def _validate_chat_request(raw: bytes) -> dict[str, Any]:
    """Raise ApiError(400, ...) when the request body is not a valid
    minimal OpenAI chat-completions request. Returns a parsed dict otherwise."""
    if not raw:
        raise ApiError(400, "empty_body", "request body must be a JSON object")
    try:
        body = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApiError(400, "invalid_json", f"body is not valid JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise ApiError(400, "invalid_body", "request body must be a JSON object")

    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise ApiError(400, "invalid_model", "'model' must be a non-empty string")
    if model != MODEL_ID:
        raise ApiError(400, "unknown_model", f"model '{model}' is not served; use '{MODEL_ID}'")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ApiError(400, "invalid_messages", "'messages' must be a non-empty array")
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ApiError(400, "invalid_message", f"messages[{i}] must be an object")
        role = msg.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise ApiError(
                400,
                "invalid_role",
                f"messages[{i}].role must be one of system|user|assistant|tool, got {role!r}",
            )
        content = msg.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise ApiError(400, "invalid_content", f"messages[{i}].content must be a string or an array of parts")
        if content is None and role == "user":
            raise ApiError(400, "missing_content", f"messages[{i}].content is required for role=user")

    tools = body.get("tools")
    if tools is not None and (
        not isinstance(tools, list)
        or not all(isinstance(t, dict) and isinstance(t.get("function", t).get("name"), str) for t in tools)
    ):
        raise ApiError(400, "invalid_tools", "'tools' must be an array of function definitions with a name")

    for key, typ in (("max_tokens", int), ("temperature", (int, float))):
        if key in body and not isinstance(body[key], typ):
            raise ApiError(400, f"invalid_{key}", f"'{key}' must be {typ}")
    if "temperature" in body:
        t = body["temperature"]
        if not (0.0 <= float(t) <= 2.0):
            raise ApiError(400, "invalid_temperature", "'temperature' must be in [0, 2]")

    return body


def chat_completions_response() -> tuple[int, dict[str, Any]]:
    """The 501 response for a valid request: inference has not been
    enabled (the parity gate has not passed for this deployment).

    Kept separate from validation so the tests can exercise both branches
    with the same handler shape.
    """
    status = HTTPStatus.NOT_IMPLEMENTED
    body = {
        "error": {
            "message": (
                f"{MODEL_ID} inference is not implemented on this deployment: "
                "the parity gate has not passed, so the engine is not enabled. "
                "Request validation succeeded; the endpoint returns 200 once "
                "a passing gate artifact is loaded."
            ),
            "type": "server_error",
            "code": "inference_unavailable",
        }
    }
    return int(status), body


def _stream_chunks(resp: dict[str, Any]) -> list[dict[str, Any]]:
    """chat.completion.chunk events for a finished completion: role, content / reasoning / tool calls
    in one delta, then the finish chunk with usage."""
    choice = resp["choices"][0]
    message = choice["message"]
    delta: dict[str, Any] = {"role": "assistant"}
    for key in ("reasoning_content", "content"):
        if message.get(key):
            delta[key] = message[key]
    if message.get("tool_calls"):
        delta["tool_calls"] = [{"index": i, **c} for i, c in enumerate(message["tool_calls"])]
    base = {"id": resp["id"], "object": "chat.completion.chunk", "model": resp["model"]}
    return [
        {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
         "usage": resp["usage"]},
    ]


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

class ApiHandler(BaseHTTPRequestHandler):
    server_version = SERVER_NAME

    def _send_json(self, status: int, payload: dict[str, Any], retry_after: int | None = None) -> None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        if retry_after is not None:
            self.send_header("Retry-After", str(retry_after))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _send_sse(self, events: list[dict[str, Any]]) -> None:
        """A finished completion as a server-sent-event stream (the engine generates it whole)."""
        data = "".join(f"data: {json.dumps(e, separators=(',', ':'))}\n\n" for e in events)
        data = (data + "data: [DONE]\n\n").encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _handle_get(self, path: str) -> None:
        if path == "/health":
            payload = health_payload()
            self._send_json(200 if payload["status"] == "ok" else 503, payload)
        elif path == "/metrics":
            self._send_json(200, metrics_payload())
        elif path in ("/v1/models", "/models"):
            self._send_json(200, models_payload())
        elif path.startswith("/v1/models/") or path.startswith("/models/"):
            model = path.split("/", 3)[-1]
            card = single_model_payload(model)
            if card is None:
                self._send_json(404, ApiError(404, "model_not_found", f"model '{model}' does not exist").to_body())
            else:
                self._send_json(200, card)
        else:
            self._send_json(404, _not_found().to_body())

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler convention)
        path = self.path.split("?", 1)[0]
        self._handle_get(path)

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._send_json(404, _not_found().to_body())
            return
        length = self.headers.get("Content-Length")
        try:
            length = int(length) if length is not None else 0
        except ValueError:
            self._send_json(400, ApiError(400, "bad_content_length", "Content-Length must be an integer").to_body())
            return
        try:
            raw = self.rfile.read(length) if length > 0 else b""
        except OSError:
            self._send_json(400, ApiError(400, "read_failed", "failed to read request body").to_body())
            return
        try:
            body = _validate_chat_request(raw)
        except ApiError as exc:
            self._send_json(exc.status, exc.to_body())
            return
        if _SERVING_ENGINE is not None:
            from frontend import engine_service

            if engine_service.cancel_enabled():
                engine_service.set_disconnect_probe(self._client_gone)
            try:
                resp = _SERVING_ENGINE.chat_completions(body, "cmpl-local")
            except engine_service.ServingError as exc:
                if exc.status == 499:  # the client is gone: nothing to send
                    return
                self._send_json(exc.status, exc.to_body(), getattr(exc, "retry_after", None))
                return
            finally:
                engine_service.clear_disconnect_probe()
            if body.get("stream"):
                self._send_sse(_stream_chunks(resp))
            else:
                self._send_json(200, resp)
            return
        status, resp_body = chat_completions_response()
        self._send_json(status, resp_body)

    def _client_gone(self) -> bool:
        """True once the peer closed its end (a readable socket that yields no bytes)."""
        import select
        import socket

        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            if not r:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - keep test output quiet
        del format, args
        pass


def set_serving_engine(engine) -> None:
    """Install the serving backend (an EngineService, or None to unset)."""
    global _SERVING_ENGINE
    _SERVING_ENGINE = engine


def make_server(host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), ApiHandler)


ENGINE_FAILED_EXIT_CODE = 3


def _watchdog(engine, server, exit_codes: list[int], interval_s: float | None = None, stop=None) -> None:
    """Fail closed: restart an engine that died, and when it cannot start stop the server with a non-zero exit
    code so the service manager restarts the whole unit (no zombie API that answers 503 forever)."""
    import os
    import time
    if interval_s is None:
        interval_s = float(os.environ.get("GRANITE4_WATCHDOG_S", "2"))
    while stop is None or not stop.is_set():
        time.sleep(interval_s)
        if not engine.supervise():
            _, reason = engine.health()
            print(f"granite4: engine failed ({reason}); exiting with code {ENGINE_FAILED_EXIT_CODE}", flush=True)
            exit_codes.append(ENGINE_FAILED_EXIT_CODE)
            server.shutdown()
            return


def main() -> None:  # pragma: no cover - process entry point
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser(
        description=f"{SERVER_NAME} (P3 serving)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--gate-artifact",
        default=os.environ.get("GRANITE4_GATE", ".gt/parity_gate.json"),
        help="path to a passing parity-gate artifact; serving is off unless it exists and validates")
    args = parser.parse_args()
    from frontend import engine_service

    set_serving_engine(engine_service.load_serving_engine(args.gate_artifact))
    server = make_server(args.host, args.port)
    state = "available" if _SERVING_ENGINE is not None else "unavailable"
    print(f"{SERVER_NAME}: {args.host}:{args.port} (inference: {state})", flush=True)
    exit_codes: list[int] = []
    if _SERVING_ENGINE is not None:
        # Load the persistent GPU engine now instead of on the first request.
        import threading
        threading.Thread(target=_SERVING_ENGINE.warm, daemon=True).start()
        threading.Thread(target=_watchdog, args=(_SERVING_ENGINE, server, exit_codes), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if _SERVING_ENGINE is not None:
            _SERVING_ENGINE.close()
    if exit_codes:
        sys.exit(exit_codes[0])
if __name__ == "__main__":
    main()
