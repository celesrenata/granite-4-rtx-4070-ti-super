#!/usr/bin/env python3
"""P5.1 Stage 3b engine-level driver (stdlib, gremlin-1 inside a GPU window). Protocol: docs/p5-1-protocols/s3b-prefill-gemm-PROTOCOL-2026-11-29.md
  p5_1_s3b_e2e.py e2e OUTDIR BIN ROUNDS NAME=ENV[,ENV..] [NAME=...]   section 2 end-to-end A/B (one engine launch per arm and round, arm order rotated)
  p5_1_s3b_e2e.py p4  OUTDIR BIN NAME=ENV[,ENV..] [NAME=...]          section 4 P4: speculative == plain greedy, 96 tokens, prompts idx 30 and 40
  p5_1_s3b_e2e.py task OUTDIR BIN ROUNDS NAME=ENV[,ENV..] [NAME=...]  32K task: cold 32,768-token prompts idx 40-42 with 256 generated tokens, wall time per request
  p5_1_s3b_e2e.py mem OUTDIR BIN LAUNCHES NAME=ENV[,ENV..] [NAME=...]  section 6: self-check reserve at the production shape, LAUNCHES per arm
ENV is a comma list of G4_*=value; the empty string or '-' means no extra environment."""
from __future__ import annotations
import json
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, "/root/p5-1-stage")
from p5_1_s2_engine import Engine, gen, load_prompts  # noqa: E402

E2E_IDX = [40, 41, 42]   # 32,768-token isolation prompts, variants 0 to 2
WARM_IDX = 0             # 1,024 tokens


def parse_arm(spec: str) -> tuple[str, dict]:
    name, _, env = spec.partition("=")
    d = {}
    for kv in (x for x in env.split(",") if x and x != "-"):
        k, _, v = kv.partition("=")
        d[k] = v
    return name, d


def launch(label: str, outdir: Path, binary: Path, env: dict, eagle: bool) -> Engine:
    # Production shape P0: 1 session, pool 147,456, max-context 147,456.
    return Engine(label, outdir, binary=binary, sessions=1, pool=147456, maxctx=147456, eagle=eagle, env=env)


def cmd_e2e(outdir: Path, binary: Path, rounds: int, arms: list[tuple[str, dict]]) -> None:
    P = load_prompts()
    n = len(arms)
    for r in range(rounds):
        for k in range(n):
            name, env = arms[(k + r) % n]
            label = f"r{r}-{name}"
            t0 = time.time()
            e = launch(label, outdir, binary, env, True)
            ready_s = time.time() - t0
            rec = {"round": r, "pos": k, "arm": name, "env": env, "ready_s": round(ready_s, 1), "requests": []}
            rid = 0
            for idx in [WARM_IDX] + E2E_IDX:
                rid += 1
                e.request(rid, P[idx]["tokens"], 16, eagle=4)
                d = e.wait_reply(rid)
                tr = e.req_trace(rid)
                rec["requests"].append({"idx": idx, "id": rid, "generated": gen(d), "target_prefill_ms": tr and tr.get("target_prefill_ms"),
                                        "prompt_tokens": tr and tr.get("prompt_tokens"), "target_prefix_matched": tr and tr.get("target_prefix_matched"),
                                        "eagle_catchup_ms": tr and tr.get("eagle_catchup_ms")})
            rec["rc"] = e.close()
            (outdir / f"{label}.json").write_text(json.dumps(rec, indent=1) + "\n")
            print(label, [q["target_prefill_ms"] for q in rec["requests"]], flush=True)


def cmd_task(outdir: Path, binary: Path, rounds: int, arms: list[tuple[str, dict]]) -> None:
    """Measured 32K task: one launch per (arm, round): 1,024-token warm-up (discarded), then 3 cold 32,768-token prompts with 256 generated tokens
    (EAGLE k4). wall_s = request line written -> reply line read, in the driver's clock; the engine's own phase times come from the request trace."""
    P = load_prompts()
    n = len(arms)
    for r in range(rounds):
        for k in range(n):
            name, env = arms[(k + r) % n]
            label = f"t{r}-{name}"
            e = launch(label, outdir, binary, env, True)
            rec = {"round": r, "pos": k, "arm": name, "env": env, "requests": []}
            rid = 0
            for idx in [WARM_IDX] + E2E_IDX:
                rid += 1
                t0 = time.time()
                e.request(rid, P[idx]["tokens"], 256 if idx != WARM_IDX else 16, eagle=4)
                d = e.wait_reply(rid)
                wall = time.time() - t0
                tr = e.req_trace(rid)
                rec["requests"].append({"idx": idx, "id": rid, "generated": gen(d), "wall_s": round(wall, 4),
                                        "target_prefill_ms": tr and tr.get("target_prefill_ms"), "decode_ms": tr and tr.get("decode_ms"),
                                        "generated_tokens": tr and tr.get("generated_tokens"), "target_prefix_matched": tr and tr.get("target_prefix_matched")})
            rec["rc"] = e.close()
            (outdir / f"{label}.json").write_text(json.dumps(rec, indent=1) + "\n")
            print(label, [q["wall_s"] for q in rec["requests"]], flush=True)
def cmd_p4(outdir: Path, binary: Path, arms: list[tuple[str, dict]]) -> None:
    P = load_prompts()
    doc = {"runs": {}}
    for name, env in arms:
        for mode, eagle in (("eagle", True), ("plain", False)):
            label = f"p4-{name}-{mode}"
            e = launch(label, outdir, binary, env, eagle)
            outs = {}
            for rid, idx in ((1, 30), (2, 40)):
                e.request(rid, P[idx]["tokens"], 96, eagle=4 if eagle else 0)
                outs[str(idx)] = gen(e.wait_reply(rid))
            e.close()
            doc["runs"][f"{name}/{mode}"] = {"env": env, "generated": outs}
            print(label, {k: (len(v) if isinstance(v, list) else v) for k, v in outs.items()}, flush=True)
    ref = None
    ok = True
    for key, run in doc["runs"].items():
        if ref is None:
            ref = run["generated"]
        ok = ok and run["generated"] == ref and all(isinstance(v, list) for v in run["generated"].values())
    doc["pass"] = ok
    doc["compared"] = list(doc["runs"])
    (outdir / "p4.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("p4:", "PASS" if ok else "FAIL")


def smi_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return int(out.stdout.strip().splitlines()[0])
    except (OSError, ValueError, subprocess.TimeoutExpired, IndexError):
        return None
def cmd_mem(outdir: Path, binary: Path, launches: int, arms: list[tuple[str, dict]]) -> None:
    """One launch per (arm, n): production shape with the startup self-check (G4_SELFCHECK_PREFILL=1, no minimum reserve), arm order rotated."""
    na = len(arms)
    for n in range(launches):
        for k in range(na):
            name, env = arms[(k + n) % na]
            label = f"m{n}-{name}"
            e = launch(label, outdir, binary, dict(env, G4_SELFCHECK_PREFILL="1"), True)
            ready = next((json.loads(x) for x in e.stdout_lines if '"ready"' in x), None)
            rec = {"launch": n, "arm": name, "env": env, "ready": ready, "smi_used_mib_after_ready": smi_used_mib()}
            rec["rc"] = e.close()
            (outdir / f"{label}.json").write_text(json.dumps(rec, indent=1) + "\n")
            print(label, (ready or {}).get("selfcheck"), rec["smi_used_mib_after_ready"], flush=True)
def main() -> int:
    mode, outdir, binary = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    outdir.mkdir(parents=True, exist_ok=True)
    if mode == "e2e":
        cmd_e2e(outdir, binary, int(sys.argv[4]), [parse_arm(a) for a in sys.argv[5:]])
    elif mode == "p4":
        cmd_p4(outdir, binary, [parse_arm(a) for a in sys.argv[4:]])
    elif mode == "task":
        cmd_task(outdir, binary, int(sys.argv[4]), [parse_arm(a) for a in sys.argv[5:]])
    elif mode == "mem":
        cmd_mem(outdir, binary, int(sys.argv[4]), [parse_arm(a) for a in sys.argv[5:]])
    else:
        raise SystemExit("mode e2e|task|p4|mem")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
