#!/usr/bin/env python3
"""Parse the engine's G4_REQ_TRACE stderr lines (P5.0) into JSONL.

Reads `granite4: req {...}` and `granite4: round {...}` lines (engine stderr or
journal output, any prefix before `granite4:` is ignored). Writes one JSON
object per request with its rounds joined by request id and the acceptance
ratios derived from the exact integer counters:

  accept_per_draft_token = accepted / proposed   (chain tokens or tree nodes)
  accept_per_round       = accepted / rounds     (mean accepted path length)
  committed_per_round    = committed / rounds

Usage: p5_0_trace.py LOG [LOG ...] > requests.jsonl   (or `-` for stdin)
"""
from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterable, Iterator

_LINE = re.compile(r"granite4: (req|round) (\{.*\})\s*$")


def parse_lines(lines: Iterable[str]) -> Iterator[tuple[str, dict]]:
    for line in lines:
        m = _LINE.search(line)
        if m is None:
            continue
        try:
            yield m.group(1), json.loads(m.group(2))
        except json.JSONDecodeError:
            continue


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def join_requests(lines: Iterable[str]) -> list[dict]:
    """Requests in log order. Round lines precede their request line and carry
    the same id; ids can repeat across a log, so rounds attach to the next
    request line with that id."""
    rounds: dict[object, list[dict]] = {}
    out: list[dict] = []
    for kind, obj in parse_lines(lines):
        if kind == "round":
            rounds.setdefault(obj.get("id"), []).append(obj)
            continue
        rec = dict(obj)
        rec["rounds"] = rounds.pop(obj.get("id"), [])
        n = obj.get("eagle_rounds") or 0
        rec["accept_per_draft_token"] = _ratio(obj.get("eagle_accepted") or 0, obj.get("eagle_proposed") or 0)
        rec["accept_per_round"] = _ratio(obj.get("eagle_accepted") or 0, n)
        rec["committed_per_round"] = _ratio(obj.get("eagle_committed") or 0, n)
        out.append(rec)
    return out


def main(argv: list[str]) -> int:
    paths = argv[1:] or ["-"]
    for path in paths:
        fh = sys.stdin if path == "-" else open(path, encoding="utf-8", errors="replace")
        with fh:
            for rec in join_requests(fh):
                print(json.dumps(rec, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
