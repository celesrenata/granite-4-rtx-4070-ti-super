"""P6 fail-closed serving: a dead or refusing engine makes /health 503 and requests 503 (never 500), the process
exits non-zero when the engine cannot start, and the 501 (gate not passed) and healthy paths are unchanged."""
from __future__ import annotations
import json
import sys
import threading
import pytest
from frontend import api, engine_service
from frontend.config import MODEL_ID
from tests.test_serving import _FakeTokenizer, _gate_dict, _http

class _Tok(_FakeTokenizer):
    def encode(self, text: str) -> list[int]:
        return [666] if "die-now" in text else [5]


_FAKE = """#!{python}
import json, os, sys
with open({log!r}, "a") as f:
    f.write("start\\\\n")
if os.path.exists({refuse!r}):
    print("refusing: reserve below the minimum", file=sys.stderr, flush=True)
    sys.exit(2)
print(json.dumps({{"ready": True}}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    if req["tokens"] == [666]:
        sys.exit(3)  # dies during the request
    print(json.dumps({{"id": req["id"], "generated": [req["tokens"][0] + 1, 2]}}), flush=True)
"""


@pytest.fixture
def rig(tmp_path):
    log, refuse = tmp_path / "starts.log", tmp_path / "refuse"
    binary = tmp_path / "engine"
    binary.write_text(_FAKE.format(python=sys.executable, log=str(log), refuse=str(refuse)))
    binary.chmod(0o755)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(json.dumps(_gate_dict(engine=str(binary), checkpoint=str(ckpt), gpu=True)))
    gate = engine_service.GateStatus.load(gate_path)
    eng = engine_service.EngineService(gate, tok=_Tok(), eos_id=2, eagle_head="")
    saved = api._SERVING_ENGINE
    api.set_serving_engine(eng)
    srv = api.make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    starts = lambda: log.read_text().count("start") if log.exists() else 0  # noqa: E731
    yield eng, srv, refuse, starts
    srv.shutdown()
    srv.server_close()
    eng.close()
    api.set_serving_engine(saved)


def _chat(srv, content="hi"):
    body = json.dumps({"model": MODEL_ID, "messages": [{"role": "user", "content": content}]}).encode()
    status, _, data = _http(srv, "POST", "/v1/chat/completions", body)
    return status, json.loads(data)


def _health(srv):
    status, _, data = _http(srv, "GET", "/health")
    return status, json.loads(data)


def test_healthy_path_unchanged(rig):
    eng, srv, _, starts = rig
    assert _health(srv)[0] == 200  # not started yet: ok
    status, body = _chat(srv)
    assert status == 200 and body["choices"][0]["message"]["content"] == "stub-reply"
    status, health = _health(srv)
    assert status == 200 and health["status"] == "ok" and health["inference"] == "available" and "reason" not in health
    assert eng.supervise() is True and starts() == 1


def test_engine_refuses_to_start(rig):
    eng, srv, refuse, starts = rig
    refuse.write_text("x")
    status, body = _chat(srv)
    assert status == 503 and body["error"]["code"] == "engine_unavailable"
    status, health = _health(srv)
    assert status == 503 and health["status"] == "error" and health["inference"] == "unavailable" and health["reason"]
    # sticky: later requests are refused without starting the engine again
    for _ in range(2):
        status, body = _chat(srv)
        assert status == 503 and body["error"]["code"] == "engine_unavailable"
    assert starts() == 1
    assert eng.supervise() is False


def test_engine_dies_while_idle_then_watchdog_restarts_it(rig):
    eng, srv, _, starts = rig
    assert _chat(srv)[0] == 200
    eng._serve._proc.kill()
    eng._serve._proc.wait()
    status, health = _health(srv)
    assert status == 503 and health["status"] == "error" and "not running" in health["reason"]
    assert eng.supervise() is True
    assert _health(srv)[0] == 200 and starts() == 2
    assert _chat(srv)[0] == 200


def test_engine_dies_during_a_request(rig):
    eng, srv, _, starts = rig
    assert _chat(srv)[0] == 200
    status, body = _chat(srv, content="die-now")
    assert status == 503 and body["error"]["code"] == "engine_failed"
    assert _health(srv)[0] == 503
    assert eng.supervise() is True and _health(srv)[0] == 200 and starts() == 2


def test_engine_dies_and_cannot_restart_exits_nonzero(rig):
    eng, srv, refuse, starts = rig
    assert _chat(srv)[0] == 200
    eng._serve._proc.kill()
    eng._serve._proc.wait()
    refuse.write_text("x")
    codes: list[int] = []

    class _Srv:
        stopped = False

        def shutdown(self):
            self.stopped = True

    fake = _Srv()
    api._watchdog(eng, fake, codes, interval_s=0.01)
    assert codes == [api.ENGINE_FAILED_EXIT_CODE] and codes[0] != 0 and fake.stopped
    assert _health(srv)[0] == 503
    status, body = _chat(srv)
    assert status == 503 and body["error"]["code"] == "engine_unavailable"


def test_gate_not_passed_still_501():
    saved = api._SERVING_ENGINE
    api.set_serving_engine(None)
    srv = api.make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        status, health = _health(srv)
        assert status == 200 and health["status"] == "ok" and health["inference"] == "unavailable"
        status, body = _chat(srv)
        assert status == 501 and body["error"]["code"] == "inference_unavailable"
    finally:
        srv.shutdown()
        srv.server_close()
        api.set_serving_engine(saved)
