#!/usr/bin/env python3
"""P5.1 Stage 3c quality run driver: scripts/golden_eval.py (frozen, unmodified) with a seeded request order.
golden_eval.py sends cases in file order, so repeated launches would reproduce each other byte for byte; the Stage 3c protocol needs launch-to-launch and
order variation inside the design, so this driver imports golden_eval, applies the same frozen-file checks and the same call/score code, and only permutes
the order of the chosen cases with random.Random(seed). Output has the golden_eval run schema (p5c_accuracy.score_run reads it).
  p5_1_s3c_quality_run.py DATASET URL SEED OUT.json [--label L]      DATASET: c9 | real50dev | real50held
Arguments equal those of run_set.sh in P5.0 window C: --max-tokens 400, concurrency 1, repeats 1, engine granite; --final with the B9 / B6 protocol."""
from __future__ import annotations
import argparse
import json
import random
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import golden_eval as ge  # noqa: E402
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=("c9", "real50dev", "real50held"))
    ap.add_argument("url")
    ap.add_argument("seed", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    try:
        if a.dataset == "c9":
            cases_path, protocol = ROOT / "benchmarks/b9/cases.json", ROOT / "benchmarks/b9/protocol.json"
            doc = json.loads(cases_path.read_text(encoding="utf-8"))
            chosen = ge.select_b9(doc["cases"], "c9-", False)
            ge.check_frozen(protocol, cases_path)
            set_name = "b9-c9"
        else:
            doc = json.loads(ge.CASES_PATH.read_text(encoding="utf-8"))
            split = json.loads(ge.SPLIT_PATH.read_text(encoding="utf-8"))
            which = "dev" if a.dataset == "real50dev" else "heldout"
            protocol = ROOT / "benchmarks/b6/protocol.json"
            chosen = ge.select(doc["cases"], split, which, which == "heldout")
            set_name = which
        order = list(chosen)
        random.Random(a.seed).shuffle(order)
        responses = ge.run(a.url, order, 400, "default", 1, "granite", 1)
        result = {"schema": "bonsai.b4.golden-run.v1", "label": a.label, "set": set_name, "thinking": "default", "max_tokens": 400, "concurrency": 1,
                  "menagerie_head": doc["menagerie_head"], "template_version": doc["template_version"], "engine": "granite", "repeats": 1, "extras": False,
                  "protocol_sha256": ge.protocol_sha256(protocol), "order_seed": a.seed, "order": [c["id"] for c in order],
                  "responses": responses, **ge.score_all(chosen, responses)}
        a.out.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result["summary"], indent=1))
        return 0
    except (ge.EvalRefusal, OSError, ValueError, KeyError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
if __name__ == "__main__":
    sys.exit(main())
