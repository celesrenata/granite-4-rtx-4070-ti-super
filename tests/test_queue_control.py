"""Queue control for RAM parking: admitted ack, bounded wait, queue bound, stats lines."""
from __future__ import annotations

import http.client
import json
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from frontend import api, engine_service
from frontend.engine_service import EngineService, GateStatus, ServeProcess, ServingError

# Acks every request, then answers it.
_FAKE_ACK = textwrap.dedent("""
    import json, sys
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        r = json.loads(line)
        if "cancel" in r:
            continue
        print(json.dumps({"engine_stats": {"parked_pages": 3, "host_used_mib": 9}}), flush=True)
        print(json.dumps({"id": r["id"], "admitted": True}), flush=True)
        print(json.dumps({"id": r["id"], "generated": [r["tokens"][0] + 1]}), flush=True)
""")

# Never acks. Logs every received line; answers an abandoned request late.
_FAKE_NO_ACK = textwrap.dedent("""
    import json, sys
    log = open(sys.argv[1], "a")
    print(json.dumps({"ready": True}), flush=True)
    first = None
    for line in sys.stdin:
        log.write(line); log.flush()
        r = json.loads(line)
        if "cancel" in r:
            # the late reply of the cancelled request, with a mismatching result
            print(json.dumps({"id": r["cancel"], "generated": [999]}), flush=True)
            continue
        if r["tokens"][0] == 2:  # a second request: ack and answer it normally
            print(json.dumps({"id": r["id"], "admitted": True}), flush=True)
            print(json.dumps({"id": r["id"], "generated": [20]}), flush=True)
""")

# Replies without ever acking (an error before admission carries no ack).
_FAKE_ERROR = textwrap.dedent("""
    import json, sys
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        r = json.loads(line)
        print(json.dumps({"id": r["id"], "error": "kv pool exhausted"}), flush=True)
""")

# Old engine: no ack, never replies.
_FAKE_SILENT = textwrap.dedent("""
    import json, sys
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        pass
""")


def _engine(tmp_path: Path, src: str, *args: str) -> list[str]:
    script = tmp_path / "fake_engine.py"
    script.write_text(src)
    return [sys.executable, str(script), *args]


def _wait_for(pred, timeout=10.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_ack_then_reply_is_a_normal_result(tmp_path):
    sp = ServeProcess(_engine(tmp_path, _FAKE_ACK), startup_timeout_s=30,
                      queue_timeout_s=5, queue_max=4)
    assert sp.request({"tokens": [4], "max_tokens": 1}, timeout_s=30) == {"generated": [5]}
    assert sp.queue_state()["waiting"] == 0
    sp.close()


def test_never_ack_gives_queue_timeout_cancel_and_live_engine(tmp_path):
    log = tmp_path / "engine.log"
    sp = ServeProcess(_engine(tmp_path, _FAKE_NO_ACK, str(log)), startup_timeout_s=30,
                      queue_timeout_s=0.5, queue_max=4)
    sp.warm()
    with pytest.raises(ServingError) as ei:
        sp.request({"tokens": [1], "max_tokens": 1}, timeout_s=30)
    assert (ei.value.status, ei.value.code, ei.value.retry_after) == (503, "queue_timeout", 30)
    assert sp._proc is not None and sp._proc.poll() is None  # the engine was not killed
    assert _wait_for(lambda: '"cancel"' in log.read_text())
    assert sp.queue_state()["timeouts"] == 1
    assert sp.queue_state()["waiting"] == 0
    # the late reply [999] for the abandoned id is dropped, not given to the next request
    assert sp.request({"tokens": [2], "max_tokens": 1}, timeout_s=30) == {"generated": [20]}
    sp.close()


def test_late_reply_for_abandoned_id_does_not_reach_single_waiter(tmp_path):
    sp = ServeProcess(_engine(tmp_path, _FAKE_SILENT), startup_timeout_s=30, queue_timeout_s=30)
    sp.warm()
    sp._abandoned.add(7)
    mine: "object" = __import__("queue").Queue()
    sp._waiters[8] = mine
    sp._route(json.dumps({"id": 7, "generated": [1]}) + "\n")
    assert mine.empty()
    sp._route(json.dumps({"generated": [2]}) + "\n")  # no id: the single-waiter fallback still works
    assert not mine.empty()
    sp.close()


def test_queue_max_rejects_at_once_without_writing(tmp_path):
    log = tmp_path / "engine.log"
    sp = ServeProcess(_engine(tmp_path, _FAKE_NO_ACK, str(log)), startup_timeout_s=30,
                      queue_timeout_s=3, queue_max=1)
    sp.warm()
    first: list[Exception] = []

    def hold() -> None:
        try:
            sp.request({"tokens": [1], "max_tokens": 1}, timeout_s=30)
        except ServingError as e:
            first.append(e)

    t = threading.Thread(target=hold)
    t.start()
    assert _wait_for(lambda: sp.queue_state()["waiting"] == 1)
    lines_before = len(log.read_text().splitlines())
    started = time.monotonic()
    with pytest.raises(ServingError) as ei:
        sp.request({"tokens": [3], "max_tokens": 1}, timeout_s=30)
    assert time.monotonic() - started < 1.0
    assert (ei.value.status, ei.value.code, ei.value.retry_after) == (503, "queue_full", 30)
    assert len(log.read_text().splitlines()) == lines_before  # nothing written for it
    assert sp.queue_state()["rejected_full"] == 1
    t.join(timeout=10)
    assert first and first[0].code == "queue_timeout"
    sp.close()


def test_error_reply_before_admission_counts_as_admitted(tmp_path):
    sp = ServeProcess(_engine(tmp_path, _FAKE_ERROR), startup_timeout_s=30, queue_timeout_s=5)
    assert sp.request({"tokens": [1], "max_tokens": 1}, timeout_s=30) == {"error": "kv pool exhausted"}
    assert sp.queue_state()["timeouts"] == 0
    sp.close()


def test_stats_line_is_stored_not_routed(tmp_path):
    sp = ServeProcess(_engine(tmp_path, _FAKE_ACK), startup_timeout_s=30, queue_timeout_s=5)
    assert sp.request({"tokens": [4], "max_tokens": 1}, timeout_s=30) == {"generated": [5]}
    assert sp.engine_stats() == {"parked_pages": 3, "host_used_mib": 9}
    sp.close()


def test_flags_off_keeps_the_old_timeout_semantics(tmp_path):
    sp = ServeProcess(_engine(tmp_path, _FAKE_SILENT), startup_timeout_s=30)
    with pytest.raises(ServingError) as ei:
        sp.request({"tokens": [1], "max_tokens": 1}, timeout_s=0.5)
    assert (ei.value.status, ei.value.code) == (504, "generation_timeout")
    assert sp._proc is None  # the old path kills the engine
    assert sp.queue_state()["waiting"] == 0


# -- EngineService wiring -----------------------------------------------------

def _gate(**over) -> GateStatus:
    return GateStatus(passed=True, checkpoint="/tmp/ckpt", checkpoint_sha="x", engine="/tmp/bin",
                      prompt="p", max_tokens=24, min_match=1.0, matched=24, rate=1.0, utc="t",
                      raw={}, gpu=True, **over)


class _Tok:
    def encode(self, text):
        return [1, 2, 3]

    def decode(self, ids, *, skip_special_tokens=False):
        return "x"


def test_command_is_unchanged_when_parking_env_is_unset(monkeypatch):
    for name in ("GRANITE4_KV_PARK_MIB", "GRANITE4_QUEUE_TIMEOUT_S", "GRANITE4_QUEUE_MAX"):
        monkeypatch.delenv(name, raising=False)
    svc = EngineService(_gate(), tok=_Tok())
    cmd = svc._serve._cmd
    assert "--kv-park-mib" not in cmd and "--queue-control" not in cmd
    assert cmd[:2] == ["/tmp/bin", "serve"]
    assert svc._serve._queue_timeout_s == 0 and svc._serve._queue_max == 0
    assert not svc.parking_enabled()


def test_parking_env_adds_flags_and_queue_defaults(monkeypatch):
    monkeypatch.setenv("GRANITE4_KV_PARK_MIB", "12432")
    monkeypatch.delenv("GRANITE4_QUEUE_TIMEOUT_S", raising=False)
    monkeypatch.delenv("GRANITE4_QUEUE_MAX", raising=False)
    defaults = EngineService(_gate(), tok=_Tok())
    cmd = defaults._serve._cmd
    assert cmd[-3:] == ["--kv-park-mib", "12432", "--queue-control"]
    assert (defaults._serve._queue_timeout_s, defaults._serve._queue_max) == (900, 32)
    monkeypatch.setenv("GRANITE4_QUEUE_TIMEOUT_S", "60")
    monkeypatch.setenv("GRANITE4_QUEUE_MAX", "5")
    on = EngineService(_gate(), tok=_Tok())
    assert (on._serve._queue_timeout_s, on._serve._queue_max) == (60, 5)


def test_kv_pool_exhausted_maps_to_400_when_parking(monkeypatch, tmp_path):
    monkeypatch.setenv("GRANITE4_KV_PARK_MIB", "12432")
    svc = EngineService(_gate(), tok=_Tok())
    svc._serve = ServeProcess(_engine(tmp_path, _FAKE_ERROR), startup_timeout_s=30)
    with pytest.raises(ServingError) as ei:
        svc._generate_ids([1, 2], 4)
    assert (ei.value.status, ei.value.code) == (400, "context_length_exceeded")
    svc.close()


def test_kv_pool_exhausted_stays_500_when_parking_off(monkeypatch, tmp_path):
    monkeypatch.delenv("GRANITE4_KV_PARK_MIB", raising=False)
    svc = EngineService(_gate(), tok=_Tok())
    svc._serve = ServeProcess(_engine(tmp_path, _FAKE_ERROR), startup_timeout_s=30)
    with pytest.raises(ServingError) as ei:
        svc._generate_ids([1, 2], 4)
    assert (ei.value.status, ei.value.code) == (500, "engine_failed")
    svc.close()


def test_abandoned_id_is_pruned_on_final_line(tmp_path):
    sp = ServeProcess(_engine(tmp_path, _FAKE_SILENT), startup_timeout_s=30, queue_timeout_s=30)
    sp.warm()
    sp._abandoned.add(7)
    sp._route(json.dumps({"id": 7, "admitted": True}) + "\n")
    assert 7 in sp._abandoned  # an ack is not final
    sp._route(json.dumps({"id": 7, "generated": [1]}) + "\n")
    assert 7 not in sp._abandoned
    sp.close()


def test_abandoned_ids_cleared_on_engine_eof(tmp_path):
    sp = ServeProcess(_engine(tmp_path, _FAKE_SILENT), startup_timeout_s=30, queue_timeout_s=30)
    sp.warm()
    sp._abandoned.add(9)
    proc = sp._proc
    proc.kill()
    assert _wait_for(lambda: not sp._abandoned)
    sp.close()


def test_abandoned_ids_cleared_on_close(tmp_path):
    sp = ServeProcess(_engine(tmp_path, _FAKE_SILENT), startup_timeout_s=30, queue_timeout_s=30)
    sp.warm()
    sp._abandoned.add(11)
    sp.close()
    assert not sp._abandoned
# -- HTTP: Retry-After, /metrics, /health ---------------------------------------

def _get(srv, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=30)
    conn.request(method, path, body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read()
    headers = dict(resp.getheaders())
    conn.close()
    return resp.status, headers, json.loads(data)


@pytest.fixture
def parked_server(monkeypatch, tmp_path):
    monkeypatch.setenv("GRANITE4_KV_PARK_MIB", "1024")
    monkeypatch.setenv("GRANITE4_QUEUE_TIMEOUT_S", "1")
    saved = api._SERVING_ENGINE
    svc = EngineService(_gate(), tok=_Tok())
    svc._serve = ServeProcess(_engine(tmp_path, _FAKE_NO_ACK, str(tmp_path / "log")),
                              startup_timeout_s=30, queue_timeout_s=1, queue_max=2)
    api.set_serving_engine(svc)
    srv = api.make_server("127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, svc
    srv.shutdown()
    srv.server_close()
    svc.close()
    api.set_serving_engine(saved)


def test_http_queue_timeout_has_retry_after_and_health_stays_ok(parked_server):
    srv, svc = parked_server
    svc._serve._route(json.dumps({"engine_stats": {"parked_pages": 11, "host_used_mib": 34}}) + "\n")
    body = json.dumps({"model": api.MODEL_ID, "messages": [{"role": "user", "content": "hi"}]}).encode()
    result: dict = {}

    def post() -> None:
        result["r"] = _get(srv, "POST", "/v1/chat/completions", body)

    t = threading.Thread(target=post)
    t.start()
    assert _wait_for(lambda: svc._serve.queue_state()["waiting"] == 1)
    status, _, health = _get(srv, "GET", "/health")
    assert status == 200 and health["status"] == "ok"
    assert health["kv_parking"]["parked_pages"] == 11 and health["kv_parking"]["waiting"] == 1
    t.join(timeout=15)
    status, headers, doc = result["r"]
    assert status == 503 and doc["error"]["code"] == "queue_timeout"
    assert headers["Retry-After"] == "30"
    status, _, metrics = _get(srv, "GET", "/metrics")
    assert metrics["kv_parking"]["enabled"] is True
    assert metrics["kv_parking"]["parked_pages"] == 11
    assert metrics["queue"]["timeouts"] == 1 and metrics["queue"]["queue_max"] == 2
    assert svc._serve._proc.poll() is None


def test_health_and_metrics_have_no_parking_fields_when_off(monkeypatch):
    monkeypatch.delenv("GRANITE4_KV_PARK_MIB", raising=False)
    saved = api._SERVING_ENGINE
    api.set_serving_engine(EngineService(_gate(), tok=_Tok()))
    try:
        assert "kv_parking" not in api.health_payload()
        m = api.metrics_payload()
        assert "kv_parking" not in m and "queue" not in m
    finally:
        api.set_serving_engine(saved)
