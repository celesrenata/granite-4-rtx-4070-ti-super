#!/usr/bin/env python3
"""P5.1 Stage 4c: the registered prompt variants for find-contradictions (unit-conversion false positives) and the DEV / HELD-OUT split of c9.
Protocol: Granite docs/p5-1-protocols/s4c-unit-conversion-PROTOCOL-2026-11-29.md. The frozen c9 files and the verifier are never changed: a variant rewrites the
messages of a find-contradictions case at request time by exact string replacement (every replacement must find its anchor text, otherwise the call is refused).
  V0 baseline (frozen text, unchanged)    V1 rule sentence    V2 two worked examples with equal-after-conversion pairs    V3 = V1 + V2    V4 decision-first TASK
Split: a find-contradictions case belongs to the cluster b9_summary.cluster_key gives (meta.facts[0], the real constant behind the pair); the cluster is DEV when
int(sha256(cluster key)[:8], 16) % 10 < 7 and HELD-OUT otherwise (the repository's golden-split convention, applied to the cluster key so that a cluster never straddles the split).
  p5_1_s4c_variants.py split OUT.json     write the split file (ids per side, counts, sha256 of the rule input)"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parents[2]
TASK_END = 'If they can both be true, or concern different things, return an empty findings list.'
RULE = (' Values that are equal after unit conversion (for example 3000 ms and 3 s) can both be true: return {"findings":[],"unknowns":[]} for them,'
        ' and never write a finding that says the values are the same.')
EX_ANCHOR = '<<<EVIDENCE id=p1 '
EXAMPLES = ('A: "Retry pause: 1500 ms." B: "RETRY_PAUSE_SECONDS = 1.5 // seconds" -> {"findings":[],"unknowns":[]}\n'
            'A: "Lock expiry: 2 minutes." B: "lock_expiry_ms = 120000" -> {"findings":[],"unknowns":[]}\n')
TASK_START = 'TASK: Decide whether evidence A and evidence B contradict each other.'
TASK_V4 = ('TASK: Compare evidence A and evidence B. Step 1: write both values for the same setting in the SAME unit (convert if needed, e.g. "A: 5 s; B: 30000 ms = 30 s"). '
           'Step 2: if the two converted values are equal, or the two items concern different things, they do not contradict: return an empty findings list. '
           'Step 3: only if they set DIFFERENT values or opposite rules for the SAME thing, return ONE finding whose claim starts with the normalized values and cites BOTH anchor ids.')
VARIANTS = ("V0", "V1", "V2", "V3", "V4")
def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"variant anchor not found exactly once: {old[:60]!r}")
    return text.replace(old, new)
def apply(variant: str, case: dict[str, Any]) -> list[dict[str, str]]:
    """Messages of `case` under `variant` (a copy; the case is not modified). Only the user message of find-contradictions cases changes."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    msgs = [dict(m) for m in case["messages"]]
    if variant == "V0" or case["operation"] != "find-contradictions":
        return msgs
    user = next(m for m in msgs if m["role"] == "user")
    t = user["content"]
    if variant in ("V1", "V3"):
        t = _replace_once(t, TASK_END, TASK_END + RULE)
    if variant in ("V2", "V3"):
        t = _replace_once(t, EX_ANCHOR, EXAMPLES + EX_ANCHOR)
    if variant == "V4":
        a = t.index(TASK_START)
        b = t.index("\nRETURN JSON SHAPE:")
        t = t[:a] + TASK_V4 + t[b:]
    user["content"] = t
    return msgs
def cluster_key(case: dict[str, Any]) -> str:
    return str((case.get("meta", {}).get("facts") or [case["id"]])[0])
def side(key: str) -> str:
    return "dev" if int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 10 < 7 else "heldout"
def split(cases: list[dict[str, Any]]) -> dict[str, Any]:
    fc = [c for c in cases if c["id"].startswith("c9-") and c["operation"] == "find-contradictions"]
    ids: dict[str, list[str]] = {"dev": [], "heldout": []}
    clusters: dict[str, set[str]] = {"dev": set(), "heldout": set()}
    for c in fc:
        s = side(cluster_key(c))
        ids[s].append(c["id"])
        clusters[s].add(cluster_key(c))
    assert not clusters["dev"] & clusters["heldout"]
    def count(s: str, **kw) -> int:
        return sum(1 for c in fc if c["id"] in set(ids[s]) and all(c.get(k) == v or c["expect"].get(k) == v for k, v in kw.items()))
    byc = {c["id"]: c for c in fc}
    summary = {s: {"n_cases": len(ids[s]), "n_clusters": len(clusters[s]),
                   "no_contradiction": sum(1 for i in ids[s] if byc[i]["expect"]["hasContradiction"] is False),
                   "no_contradiction_conv": sum(1 for i in ids[s] if byc[i]["expect"]["hasContradiction"] is False and byc[i]["variant"] == "conv"),
                   "no_contradiction_diffsubj": sum(1 for i in ids[s] if byc[i]["expect"]["hasContradiction"] is False and byc[i]["variant"] == "diffsubj"),
                   "no_contradiction_equal": sum(1 for i in ids[s] if byc[i]["expect"]["hasContradiction"] is False and byc[i]["variant"] == "equal"),
                   "contradiction": sum(1 for i in ids[s] if byc[i]["expect"]["hasContradiction"] is True),
                   "conv_fp_clusters": len({cluster_key(byc[i]) for i in ids[s] if byc[i]["expect"]["hasContradiction"] is False and byc[i]["variant"] == "conv"})} for s in ids}
    return {"schema": "granite.p5-1.s4c.split.v1", "rule": "cluster = meta.facts[0]; dev if int(sha256(cluster)[:8],16) % 10 < 7 else heldout",
            "scope": "c9 find-contradictions cases only (320); other operations are not touched by any variant", "summary": summary,
            "dev": sorted(ids["dev"]), "heldout": sorted(ids["heldout"])}
def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "split":
        cases = json.loads((ROOT / "benchmarks/b9/cases.json").read_text())["cases"]
        out = split(cases)
        Path(argv[1]).write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out["summary"], indent=1))
        return 0
    print(__doc__)
    return 2
if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
