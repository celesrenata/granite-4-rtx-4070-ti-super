#!/usr/bin/env python3
"""P5.1 Stage 4 evaluation driver: the frozen scripts/golden_eval.py (unmodified) with a chosen request order, optional extra passes and optional
request-body additions. Output has the golden_eval run schema (p5c_accuracy.score_run reads it); `repeat` is the pass index.
  p5_1_s4_run.py DATASET URL OUT.json [--order file|seed:N] [--passes K] [--body-extra JSON] [--label L] [--ids-file F] [--variant NAME] [--limit N]
DATASET: c9 | s9 (the unscored B9 shakedown set, no frozen check) | real50dev | real50held. `--order file` keeps the frozen file order (what B9 and the P5.0 rerun sent); `seed:N` is random.Random(N).shuffle of that order
(Stage 3c used the seeds 20261201 to 20261203). With --passes K the whole ordered list is sent K times in one process lifetime (pass 0, 1, ...).
--body-extra adds keys to every request body (Stage 4a sampling control: {"temperature":0.7,"seed":99}); the messages are never changed unless --variant is given.
--ids-file FILE keeps only the case ids listed in FILE (JSON list or {"ids":[...]}), --variant NAME rewrites the find-contradictions TASK text with the
registered Stage 4c variant (benchmarks/p5-1/p5_1_s4c_variants.py); both are used by Stage 4c only, with concurrency 1, max_tokens 400, no retries, as in golden_eval."""
from __future__ import annotations
import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import golden_eval as ge  # noqa: E402
def order_cases(chosen: list[dict[str, Any]], spec: str) -> list[dict[str, Any]]:
    order = list(chosen)
    if spec == "file":
        return order
    if spec.startswith("seed:"):
        random.Random(int(spec[5:])).shuffle(order)
        return order
    raise ValueError(f"unknown --order {spec!r} (file | seed:N)")
def run_passes(url: str, order: list[dict[str, Any]], passes: int, body_extra: dict[str, Any], model: str, messages_for=None) -> list[dict[str, Any]]:
    """Sequential calls, never retried. build_body is the frozen one; body_extra and messages_for are applied on top (sampling control, 4c prompt variants)."""
    out = []
    for p in range(passes):
        for c in order:
            body = ge.build_body(c, 400, "default", "granite", model)
            if messages_for is not None:
                body["messages"] = messages_for(c)
            body.update(body_extra)
            out.append({"case_id": c["id"], "repeat": p, "attempt": 0, **ge.call(url, body, headers=ge.GRANITE_HEADERS)})
    return out
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("c9", "s9", "real50dev", "real50held"))
    ap.add_argument("url")
    ap.add_argument("out", type=Path)
    ap.add_argument("--order", default="file")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--body-extra", default="{}")
    ap.add_argument("--label", default="")
    ap.add_argument("--ids-file", type=Path)
    ap.add_argument("--variant", default="")
    ap.add_argument("--limit", type=int, default=0, help="Stage 4a addendum 2: only the first N cases of the ordered list (history arms)")
    a = ap.parse_args()
    try:
        if a.dataset == "c9":
            cases_path, protocol = ROOT / "benchmarks/b9/cases.json", ROOT / "benchmarks/b9/protocol.json"
            doc = json.loads(cases_path.read_text(encoding="utf-8"))
            chosen = ge.select_b9(doc["cases"], "c9-", False)
            ge.check_frozen(protocol, cases_path)
            set_name = "b9-c9"
        elif a.dataset == "s9":
            cases_path, protocol = ROOT / "benchmarks/b9/cases.json", ROOT / "benchmarks/b9/protocol.json"
            doc = json.loads(cases_path.read_text(encoding="utf-8"))
            chosen = ge.select_b9(doc["cases"], "s9-", False)
            set_name = "b9-s9"
        else:
            doc = json.loads(ge.CASES_PATH.read_text(encoding="utf-8"))
            split = json.loads(ge.SPLIT_PATH.read_text(encoding="utf-8"))
            which = "dev" if a.dataset == "real50dev" else "heldout"
            protocol = ROOT / "benchmarks/b6/protocol.json"
            chosen = ge.select(doc["cases"], split, which, which == "heldout")
            set_name = which
        if a.ids_file:
            j = json.loads(a.ids_file.read_text())
            keep = set(j["ids"] if isinstance(j, dict) else j)
            chosen = [c for c in chosen if c["id"] in keep]
            if not chosen:
                raise ge.EvalRefusal("--ids-file selects no case")
        messages_for = None
        if a.variant:
            import p5_1_s4c_variants as v4c
            messages_for = lambda c: v4c.apply(a.variant, c)  # noqa: E731
        order = order_cases(chosen, a.order)
        if a.limit:
            order = order[: a.limit]
            chosen = order
        extra = json.loads(a.body_extra)
        t0 = time.time()
        responses = run_passes(a.url, order, a.passes, extra, ge.discover_granite_model(a.url), messages_for)
        result = {"schema": "bonsai.b4.golden-run.v1", "label": a.label, "set": set_name, "thinking": "default", "max_tokens": 400, "concurrency": 1,
                  "menagerie_head": doc["menagerie_head"], "template_version": doc["template_version"], "engine": "granite", "repeats": a.passes, "extras": False,
                  "protocol_sha256": ge.protocol_sha256(protocol), "order": [c["id"] for c in order], "order_spec": a.order, "body_extra": extra,
                  "variant": a.variant or None, "wall_s": round(time.time() - t0, 1), "responses": responses, **ge.score_all(chosen, responses)}
        a.out.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result["summary"], indent=1))
        return 0
    except (ge.EvalRefusal, OSError, ValueError, KeyError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
if __name__ == "__main__":
    sys.exit(main())
