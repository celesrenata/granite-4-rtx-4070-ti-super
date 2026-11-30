#!/usr/bin/env python3
"""Check that numbers tagged in the P5.0 and P5.1 docs equal the values in the raw-result JSON.
Same semantics as Bonsai scripts/check_docs_numbers.py. Tag written directly after the number:
    190.96<!-- p5:peak:bf16.tflops_median -->
    2.18<!-- p5:baseline:cached_25k.cached.wall_median_s -->
    0.610<!-- p5:crossed:runs.P810live-c9.metrics.v2.risk_accuracy.value -->
Sources map to docs/p5-0-results/*/analysis/*.json (see SOURCES). Path segments are dict keys
or list indexes (a dict key may contain dots) or name[key=value] selectors. The JSON value is
rounded to the decimals the doc shows; commas are ignored. A tagged value must exist: a missing
file or path is an error. Exit 0 when every tag matches, 1 on any mismatch or unresolved path.
Usage: python3 scripts/p5_0_docs_check.py [REPO_ROOT]
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path
from typing import Any

DOCS = ["docs/p5-0.md", "docs/p5-1.md", "docs/p6.md", "docs/deployment.md", "docs/journey.md", "docs/memory.md", "docs/phases.md"]
R = "docs/p5-0-results"
SOURCES = {
    "baseline": f"{R}/a/analysis/baseline.json", "concurrency": f"{R}/a/analysis/concurrency.json",
    "stall": f"{R}/a/analysis/stall.json", "exactness": f"{R}/a/analysis/exactness.json",
    "amemory": f"{R}/a/analysis/memory.json", "sweep": f"{R}/a/analysis/sweep.json",
    "acceptance": f"{R}/a/analysis/acceptance.json",
    "peak": f"{R}/b/analysis/peak.json", "breakdown": f"{R}/b/analysis/prefill_breakdown.json",
    "headroom": f"{R}/b/analysis/headroom.json", "memory": f"{R}/b/analysis/memory.json",
    "crossed": f"{R}/c/analysis/crossed.json",
    # P5.1 Stage 1 (docs/p5-1-results/s1/analysis/*.json)
    "s1iso": "docs/p5-1-results/s1/analysis/iso.json", "s1mem": "docs/p5-1-results/s1/analysis/memory.json",
    "s1fc": "docs/p5-1-results/s1/analysis/failclosed.json", "s1audit": "docs/p5-1-results/s1/analysis/audit.json",
    # P5.1 Stage 2 (docs/p5-1-results/s2/analysis/*.json)
    "s2ident": "docs/p5-1-results/s2/analysis/ident.json", "s2stall": "docs/p5-1-results/s2/analysis/stall.json",
    "s2matrix": "docs/p5-1-results/s2/analysis/matrix.json", "s2faults": "docs/p5-1-results/s2/analysis/faults.json",
    "s2sess": "docs/p5-1-results/s2/analysis/sessions.json", "s2sverd": "docs/p5-1-results/s2/analysis/sessions-verdict.json",
    "s2idle": "docs/p5-1-results/s2/analysis/idle.json", "s2res": "docs/p5-1-results/s2/analysis/reserve.json",
    # P5.1 Stage 3a (docs/p5-1-results/s3a/analysis/*.json): micro = granite4-prefill-attn-bench, e2e = engine target_prefill_ms
    "s3amicro": "docs/p5-1-results/s3a/analysis/micro-identity.json", "s3ashuf": "docs/p5-1-results/s3a/analysis/micro-shuffled.json",
    "s3astack": "docs/p5-1-results/s3a/analysis/micro-stack.json", "s3ae2e": "docs/p5-1-results/s3a/analysis/e2e.json",
    "s3adev": "docs/p5-1-results/s3a/analysis/dev.json", "s3ancu": "docs/p5-1-results/s3a/analysis/ncu.json",
    "s3afmicro": "docs/p5-1-results/s3a/analysis/final-micro.json", "s3afe2e": "docs/p5-1-results/s3a/analysis/final-e2e.json",
    "s3afdev": "docs/p5-1-results/s3a/analysis/final-dev.json", "s3afp4": "docs/p5-1-results/s3a/analysis/final-p4.json",
    "s3afpar": "docs/p5-1-results/s3a/analysis/final-parity.json", "s3afp4s1": "docs/p5-1-results/s3a/analysis/final-p4s1.json", "s3afncu": "docs/p5-1-results/s3a/analysis/final-ncu.json",
    "s3ap4": "docs/p5-1-results/s3a/analysis/p4-prerevert.json", "s3apar": "docs/p5-1-results/s3a/analysis/parity-prerevert.json",
    # P5.1 Stage 3b (docs/p5-1-results/s3b/analysis/*.json): micro = granite4-prefill-gemm-bench (GEMMs only), e2e = engine target_prefill_ms,
    # task = measured 32K prompt + 256 tokens wall time, mem = startup self-check reserve
    "s3bmicro": "docs/p5-1-results/s3b/analysis/micro-identity.json", "s3bbd": "docs/p5-1-results/s3b/analysis/breakdown.json",
    "s3bncu": "docs/p5-1-results/s3b/analysis/ncu.json", "s3be2e": "docs/p5-1-results/s3b/analysis/e2e.json",
    "s3bmem": "docs/p5-1-results/s3b/analysis/mem.json", "s3bdev": "docs/p5-1-results/s3b/analysis/dev-first-build.json",
    "s3bfdev": "docs/p5-1-results/s3b/analysis/final-dev.json", "s3bfmicro": "docs/p5-1-results/s3b/analysis/final-micro.json",
    "s3bfe2e": "docs/p5-1-results/s3b/analysis/final-e2e.json", "s3bftask": "docs/p5-1-results/s3b/analysis/final-task.json",
    "s3bftask3a": "docs/p5-1-results/s3b/analysis/final-task-vs-default3a.json", "s3bfp4": "docs/p5-1-results/s3b/analysis/final-p4.json",
    "s3bfp4s1": "docs/p5-1-results/s3b/analysis/final-p4s1.json", "s3bfpar": "docs/p5-1-results/s3b/analysis/final-parity.json",
    # P5.1 Stage 3c (docs/p5-1-results/s3c/analysis/*.json): micro = granite4-fp8-gemm-bench (run 1 plain accumulation, run 2 promoted kernels),
    # w7 = engine windows (device tests, P4, e2e target_prefill_ms, measured 32K task), quality = c9 + real50 paired analysis
    "s3cmicro1": "docs/p5-1-results/s3c/analysis/micro-run1.json", "s3cmicro2": "docs/p5-1-results/s3c/analysis/micro-run2.json",
    "s3cdev": "docs/p5-1-results/s3c/analysis/w7-dev.json", "s3cp4": "docs/p5-1-results/s3c/analysis/w7-p4.json",
    "s3cp4s1": "docs/p5-1-results/s3c/analysis/w7-p4s1.json", "s3cp4fp8": "docs/p5-1-results/s3c/analysis/w7-p4fp8.json",
    "s3ce2e": "docs/p5-1-results/s3c/analysis/w7-e2e.json", "s3ctask": "docs/p5-1-results/s3c/analysis/w7-task.json",
    "s3cquality": "docs/p5-1-results/s3c/analysis/quality.json",
    # P5.1 Stage 4 (docs/p5-1-results/s4*/analysis/*.json): 4a drift controls (all three windows merged), 4b memory fit and KV-format accuracy,
    # 4c prompt variants (DEV selection, HELD-OUT confirmation), 4d evidence post-filter
    "s4a": "docs/p5-1-results/s4a/analysis/drift.json", "s4b": "docs/p5-1-results/s4b/analysis/kv-format.json",
    "s4cdev": "docs/p5-1-results/s4c/analysis/dev.json", "s4cheld": "docs/p5-1-results/s4c/analysis/heldout.json",
    "s4d": "docs/p5-1-results/s4d/analysis/filter.json",
}
# P6 sources are discovered: docs/p6-results/<stage>/analysis/<name>.json is source `<stage>_<name>` (non-word characters become `_`), tagged <!-- p6:<stage>_<name>:path -->
P6_RESULTS = "docs/p6-results"
TAG = re.compile(r"(-?[\d,]*\d(?:\.\d+)?)\s*<!-- p[56]:(\w+):([^ ]+) -->")
SEL = re.compile(r"^(\w+)\[(\w+)=([^\]]+)\]$")


def resolve(data: Any, path: str) -> Any:
    cur, segs, i = data, path.split("."), 0
    while i < len(segs):
        seg = segs[i]
        m = SEL.match(seg)
        if m:
            name, key, val = m.groups()
            matches = [x for x in cur[name] if str(x.get(key)) == val]
            if len(matches) != 1:
                raise KeyError(f"{seg}: {len(matches)} matches")
            cur = matches[0]
        elif isinstance(cur, list):
            cur = cur[int(seg)]
        else:
            j = i
            while seg not in cur and j + 1 < len(segs):
                j += 1
                seg = seg + "." + segs[j]
            cur = cur[seg]
            i = j
        i += 1
    return cur


def check_text(text: str, sources: dict[str, Any], label: str) -> tuple[int, list[str]]:
    errs, n = [], 0
    for m in TAG.finditer(text):
        n += 1
        shown, src, path = m.groups()
        if src not in sources:
            errs.append(f"{label}: unknown or missing source {src}")
            continue
        try:
            val = resolve(sources[src], path)
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            errs.append(f"{label}: {src}:{path} unresolved ({exc})")
            continue
        num = shown.replace(",", "")
        decimals = len(num.split(".")[1]) if "." in num else 0
        try:
            want = round(float(val), decimals)
        except (TypeError, ValueError):
            errs.append(f"{label}: {src}:{path} is not a number ({val!r})")
            continue
        if abs(float(num) - want) > 10 ** (-decimals) / 2 + 1e-9:
            errs.append(f"{label}: {src}:{path} doc shows {shown}, JSON has {val} (rounded {want})")
    return n, errs


def p6_sources(root: Path) -> dict[str, str]:
    """{source name: relative path} for every docs/p6-results/<stage>/analysis/*.json."""
    out = {}
    for p in sorted((root / P6_RESULTS).glob("*/analysis/*.json")):
        out[re.sub(r"\W", "_", f"{p.parent.parent.name}_{p.stem}")] = str(p.relative_to(root))
    return out


def main(argv: list[str]) -> int:
    root = Path(argv[0]) if argv else Path(__file__).resolve().parent.parent
    sources = {k: json.loads((root / v).read_text()) for k, v in {**SOURCES, **p6_sources(root)}.items() if (root / v).exists()}
    total, errs = 0, []
    for d in DOCS:
        p = root / d
        if p.exists():
            n, e = check_text(p.read_text(), sources, d)
            total += n
            errs += e
    for e in errs:
        print("MISMATCH", e)
    print(f"{total} tagged numbers checked, {len(errs)} mismatches")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
