#!/usr/bin/env python3
"""P6 stage 2 fail-closed device test client (stdlib, gremlin-1, inside a window). Observes the staged P6 frontend while its engine is killed.
  p6_fault.py kill1|kill2|chain CLIENT_ROOT BIN OUT.json [--url URL] [--unit UNIT]
kill1: wait for health ok, send a cold 32K request, kill -9 the engine (matched by /proc exe == BIN) 5 s later (mid-prefill), then poll /health every 0.5 s and a short
       chat every 3 s for 75 s.  kill2: as kill1, then wait for health ok again, kill -9 the engine once more, poll for 75 s.
Every record is kept with a timestamp; nothing is judged here (the protocol criteria G8 are read from the JSON by the stage README)."""
from __future__ import annotations
import json, os, signal, subprocess, sys, threading, time, urllib.request, urllib.error
from pathlib import Path

def http(url, body=None, timeout=300):
    t0 = time.time()
    try:
        req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as f:
            data = f.read()
            return {"status": f.status, "body_head": data[:200].decode("utf-8", "replace"), "wall_s": round(time.time() - t0, 3)}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "body_head": e.read()[:200].decode("utf-8", "replace"), "wall_s": round(time.time() - t0, 3)}
    except Exception as e:  # noqa: BLE001
        return {"status": 0, "error": f"{type(e).__name__}: {e}", "wall_s": round(time.time() - t0, 3)}

def engine_pids(binary):
    real = os.path.realpath(binary)
    out = []
    for p in subprocess.run(["pgrep", "-x", "granite4-infer"], capture_output=True, text=True).stdout.split():
        try:
            if os.path.realpath(f"/proc/{p}/exe") == real:
                out.append(int(p))
        except OSError:
            pass
    return out

def unit_state(unit):
    r = subprocess.run(["systemctl", "show", unit, "-p", "ActiveState,SubState,NRestarts,ExecMainStatus,Result"], capture_output=True, text=True)
    return dict(l.split("=", 1) for l in r.stdout.split() if "=" in l)

def wait_health(url, secs):
    end = time.time() + secs
    while time.time() < end:
        r = http(url + "/health", timeout=3)
        if r["status"] == 200 and '"ok"' in r.get("body_head", ""):
            return True
        time.sleep(0.5)
    return False

def main() -> int:
    mode, root, binary, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
    url = "http://127.0.0.1:2711"
    unit = sys.argv[sys.argv.index("--unit") + 1] if "--unit" in sys.argv else ""
    sys.path.insert(0, str(Path(root) / "scripts"))
    import p5_run as pr  # noqa: E402
    doc = pr.load_doc(Path(root), "doc_32k")
    log = {"mode": mode, "events": [], "polls": [], "inflight": None}
    t00 = time.time()
    def ev(what, **kw):
        log["events"].append({"t": round(time.time() - t00, 3), "what": what, **kw})
    ev("start", health_ok=wait_health(url, 300), engine_pids=engine_pids(binary), unit=unit_state(unit) if unit else None)
    if not engine_pids(binary):
        # the engine process is spawned lazily on the first request in the P5.1 frontend; the warm request is made by the caller. Fail visibly.
        ev("no engine process before the test")
    def long_req(tag):
        log.setdefault("long", {})[tag] = http(url + "/v1/chat/completions", {"model": "granite-4.2-8b", "max_tokens": 256, "temperature": 0,
            "messages": [{"role": "user", "content": f"fault test {tag} {time.time()}\n" + doc + pr.Q_SUM}]}, timeout=400)
    def poll(secs, tag):
        end = time.time() + secs
        nxt_chat = 0.0
        while time.time() < end:
            now = time.time()
            rec = {"t": round(now - t00, 3), "tag": tag, "health": http(url + "/health", timeout=3)}
            if now >= nxt_chat:
                rec["chat"] = http(url + "/v1/chat/completions", {"model": "granite-4.2-8b", "max_tokens": 4, "temperature": 0, "messages": [{"role": "user", "content": "Say hi."}]}, timeout=60)
                nxt_chat = now + 3
            rec["unit"] = unit_state(unit) if unit else None
            log["polls"].append(rec)
            time.sleep(0.5)
    if mode == "chain":
        # W4b: kill the engine each time a new engine process appears (no request, no wait), up to 4 kills, then poll until the unit settles (G8 c).
        for k in range(4):
            end = time.time() + 60
            pids = []
            while time.time() < end and not pids:
                pids = engine_pids(binary)
                time.sleep(0.2)
            ev("killing engine", tag=f"chain{k + 1}", pids=pids)
            for p in pids:
                os.kill(p, signal.SIGKILL)
            poll(10, f"chain{k + 1}")
            if mode == "chain" and not http(url + "/health", timeout=3)["status"] in (200, 503):
                ev("health unreachable (process exited)", tag=f"chain{k + 1}")
        poll(60, "settle")
        ev("end", health=http(url + "/health", timeout=3), unit=unit_state(unit) if unit else None)
        out.write_text(json.dumps(log, indent=1) + "\n")
        print("fault client done", out)
        return 0
    rounds = 1 if mode == "kill1" else 2
    for k in range(rounds):
        tag = f"kill{k + 1}"
        th = threading.Thread(target=long_req, args=(tag,)); th.start()
        time.sleep(5)
        pids = engine_pids(binary)
        ev("killing engine", tag=tag, pids=pids)
        for p in pids:
            os.kill(p, signal.SIGKILL)
        poll(75, tag)
        th.join(timeout=5)
        ev("after poll", tag=tag, health_ok=wait_health(url, 90) if k + 1 < rounds else None, unit=unit_state(unit) if unit else None)
        # a recovered engine needs a warm request before the next kill (the engine is spawned by the request path)
        if k + 1 < rounds:
            http(url + "/v1/chat/completions", {"model": "granite-4.2-8b", "max_tokens": 4, "temperature": 0, "messages": [{"role": "user", "content": "Say hi."}]}, timeout=900)
    ev("end", health=http(url + "/health", timeout=3), unit=unit_state(unit) if unit else None)
    out.write_text(json.dumps(log, indent=1) + "\n")
    print("fault client done", out)
    return 0
if __name__ == "__main__":
    sys.exit(main())
