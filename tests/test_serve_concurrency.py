"""ServeProcess multiplexes concurrent requests over one engine by request id."""
from __future__ import annotations

import sys
import textwrap
import threading
from pathlib import Path

from frontend.engine_service import ServeProcess

# A fake engine: reports ready, collects two requests, answers them in REVERSE
# order (as a concurrent engine may), echoing each request's id.
_FAKE_REORDERING = textwrap.dedent("""
    import json, sys
    print(json.dumps({"ready": True}), flush=True)
    reqs = [json.loads(sys.stdin.readline()) for _ in range(2)]
    for r in reversed(reqs):
        print(json.dumps({"id": r["id"], "generated": [r["tokens"][0] * 10]}), flush=True)
""")

# A pre-id engine: one request at a time, no id in the reply.
_FAKE_LEGACY = textwrap.dedent("""
    import json, sys
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        r = json.loads(line)
        print(json.dumps({"generated": [r["tokens"][0] + 1]}), flush=True)
""")


def _engine(tmp_path: Path, src: str) -> list[str]:
    script = tmp_path / "fake_engine.py"
    script.write_text(src)
    return [sys.executable, str(script)]


def test_concurrent_requests_get_their_own_replies(tmp_path: Path) -> None:
    sp = ServeProcess(_engine(tmp_path, _FAKE_REORDERING), startup_timeout_s=30)
    sp.warm()
    results: dict[int, dict] = {}

    def ask(tok: int) -> None:
        results[tok] = sp.request({"tokens": [tok], "max_tokens": 1}, timeout_s=30)

    threads = [threading.Thread(target=ask, args=(t,)) for t in (3, 7)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    sp.close()
    assert results[3] == {"generated": [30]}
    assert results[7] == {"generated": [70]}


def test_reply_without_id_goes_to_the_only_request(tmp_path: Path) -> None:
    sp = ServeProcess(_engine(tmp_path, _FAKE_LEGACY), startup_timeout_s=30)
    assert sp.request({"tokens": [4], "max_tokens": 1}, timeout_s=30) == {"generated": [5]}
    assert sp.request({"tokens": [9], "max_tokens": 1}, timeout_s=30) == {"generated": [10]}
    sp.close()


# P5.1 stage 2: an engine that holds a request until it receives {"cancel": id}, then answers it
# with the engine's "cancelled" error. Without a cancel line it answers after the cancel never
# arrives (a 2 s sleep stands in for a long generation).
_FAKE_CANCELLABLE = textwrap.dedent("""
    import json, sys, threading, time
    print(json.dumps({"ready": True}), flush=True)
    seen = []
    req = json.loads(sys.stdin.readline())
    def late():
        time.sleep(2.0)
        if not seen:
            print(json.dumps({"id": req["id"], "generated": [1]}), flush=True)
    threading.Thread(target=late, daemon=True).start()
    for line in sys.stdin:
        d = json.loads(line)
        seen.append(d)
        if d.get("cancel") == req["id"]:
            print(json.dumps({"id": req["id"], "error": "cancelled"}), flush=True)
            break
""")


def test_cancel_line_only_when_enabled_and_client_gone(tmp_path: Path, monkeypatch) -> None:
    from frontend import engine_service
    from frontend.engine_service import ServingError
    gone = threading.Event()
    # Disabled (default): the probe is never consulted, the request waits for its reply.
    monkeypatch.delenv("GRANITE_ENGINE_CANCEL", raising=False)
    sp = ServeProcess(_engine(tmp_path, _FAKE_CANCELLABLE), startup_timeout_s=30)
    engine_service.set_disconnect_probe(gone.is_set)
    gone.set()
    try:
        assert sp.request({"tokens": [1], "max_tokens": 1}, timeout_s=30) == {"generated": [1]}
    finally:
        engine_service.clear_disconnect_probe()
        sp.close()
    # Enabled: the departed client makes the request send the cancel line and fail with 499.
    monkeypatch.setenv("GRANITE_ENGINE_CANCEL", "1")
    sp = ServeProcess(_engine(tmp_path, _FAKE_CANCELLABLE), startup_timeout_s=30)
    engine_service.set_disconnect_probe(gone.is_set)
    try:
        try:
            sp.request({"tokens": [1], "max_tokens": 1}, timeout_s=30)
            raise AssertionError("expected ServingError")
        except ServingError as exc:
            assert exc.status == 499
    finally:
        engine_service.clear_disconnect_probe()
        sp.close()
    # Enabled but the client stays: the reply is returned normally.
    gone.clear()
    sp = ServeProcess(_engine(tmp_path, _FAKE_CANCELLABLE), startup_timeout_s=30)
    engine_service.set_disconnect_probe(gone.is_set)
    try:
        assert sp.request({"tokens": [1], "max_tokens": 1}, timeout_s=30) == {"generated": [1]}
    finally:
        engine_service.clear_disconnect_probe()
        sp.close()
