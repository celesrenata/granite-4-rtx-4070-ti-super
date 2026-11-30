"""Evidence post-filter for find-contradictions replies (vendored from the P5.1 Stage 4d prototype, Bonsai scripts/p5_1_evidence_filter.py
sha256 dbf85890beffc8d3d193eededc4e0857fa6c44a563074b3ab560255ac7629ca4; filter logic unchanged).

A finding survives when it cites two distinct existing anchors, the verifier finds no problem (F0), and the quantities of its two evidence items
are not equal after unit conversion (F1). Level 0 = F0, 1 = F0+F1, 2 = F0+F1+F2 (exploratory, costs recall; not offered by the API flag).
Only the case operation and evidence are read. The API wiring (`apply_to_content`) is at the end of this file.
"""
from __future__ import annotations
import json
import re
from typing import Any
from frontend import evidence_verify as gv
TIME = {"ms": 1.0, "millisecond": 1.0, "milliseconds": 1.0, "s": 1000.0, "sec": 1000.0, "secs": 1000.0, "second": 1000.0, "seconds": 1000.0,
        "min": 60000.0, "mins": 60000.0, "minute": 60000.0, "minutes": 60000.0, "h": 3600000.0, "hr": 3600000.0, "hrs": 3600000.0, "hour": 3600000.0, "hours": 3600000.0,
        "day": 86400000.0, "days": 86400000.0, "week": 604800000.0, "weeks": 604800000.0}
SIZE = {"b": 1.0, "byte": 1.0, "bytes": 1.0, "kb": 1000.0, "kib": 1024.0, "mb": 1e6, "mib": 1048576.0, "gb": 1e9, "gib": 1073741824.0, "tb": 1e12, "tib": 1099511627776.0}
OTHER = ("retry", "retries", "attempt", "attempts", "request", "requests", "row", "rows", "user", "users", "call", "calls", "file", "files", "line", "lines", "character", "characters",
         "char", "chars", "percent", "%")
ALL_UNITS = sorted(set(TIME) | set(SIZE) | set(OTHER), key=len, reverse=True)
UNIT_RX = "|".join(re.escape(u) for u in ALL_UNITS)
# number, optional space, unit word (glued or spaced); or number followed by a comment marker and a unit word ("= 3 // seconds", ": 10  # seconds")
QTY_RX = re.compile(rf"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:(?:[/#;:\-]+\s*)*)({UNIT_RX})(?![a-z])", re.I)
NAME_UNIT_RX = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_(MS|SECONDS|SECS|MINUTES|HOURS|DAYS|BYTES|KB|MB|GB|ATTEMPTS|RETRIES)\b\s*[:=]\s*(\d+(?:\.\d+)?)")
NAME_UNIT = {"MS": "ms", "SECONDS": "s", "SECS": "s", "MINUTES": "min", "HOURS": "h", "DAYS": "days", "BYTES": "bytes", "KB": "kb", "MB": "mb", "GB": "gb", "ATTEMPTS": "attempts", "RETRIES": "retries"}
def _canon(unit: str) -> tuple[str, float]:
    u = unit.lower()
    if u in TIME:
        return "time", TIME[u]
    if u in SIZE:
        return "size", SIZE[u]
    base = {"retries": "retry", "attempts": "attempt", "requests": "request", "rows": "row", "users": "user", "calls": "call", "files": "file", "lines": "line",
            "characters": "char", "chars": "char", "character": "char", "percent": "%"}.get(u, u)
    return "other:" + base, 1.0
def quantities(text: str) -> list[tuple[str, float]]:
    """(dimension, value in the base unit of that dimension) for each quantity found in an evidence text; duplicates of the same span are merged."""
    found: dict[tuple[int, str], tuple[str, float]] = {}
    for m in QTY_RX.finditer(text):
        dim, f = _canon(m.group(2))
        found[(m.start(1), dim)] = (dim, float(m.group(1)) * f)
    for m in NAME_UNIT_RX.finditer(text):
        dim, f = _canon(NAME_UNIT[m.group(1)])
        found.setdefault((m.start(2), dim), (dim, float(m.group(2)) * f))
    # the same number may be matched by both patterns at different offsets: keep distinct (dimension, value) pairs
    return sorted(set(found.values()))
def same_value(text_a: str, text_b: str) -> bool | None:
    """True when comparable quantity pairs exist and all are equal, False when a comparable pair differs, None when no pair is comparable."""
    qa, qb = quantities(text_a), quantities(text_b)
    pairs = [(x, y) for (da, x) in qa for (db, y) in qb if da == db]
    if not pairs:
        return None
    eq = [abs(x - y) <= 1e-9 * max(1.0, abs(x), abs(y)) for x, y in pairs]
    return all(eq)
GENERIC = set("default by the set to is of operators should expect timeout max min maximum minimum limit size time wait const".split())
def _words(text: str) -> set[str]:
    t = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)             # camelCase
    t = re.sub(rf"\b\d+(?:\.\d+)?\s*(?:{UNIT_RX})?\b", " ", t, flags=re.I)
    ws = {w for w in re.split(r"[^A-Za-z]+", t.lower()) if len(w) > 2}
    ws -= set(ALL_UNITS) | GENERIC
    return {w[:-1] if w.endswith("s") and len(w) > 4 else w for w in ws}
def shares_setting(text_a: str, text_b: str) -> bool:
    return bool(_words(text_a) & _words(text_b))
def filter_finding(case: dict[str, Any], finding: dict[str, Any], level: int) -> tuple[bool, str]:
    """(keep, reason). Only case['evidence'] is read."""
    anchors = [a for a in finding.get("anchorIds", []) if isinstance(a, str)] if isinstance(finding.get("anchorIds"), list) else []
    ev = {e["id"]: e for e in case["evidence"]}
    distinct = sorted({a for a in anchors if a in ev})
    if len(distinct) < 2:
        return False, "F0:fewer-than-two-distinct-existing-anchors"
    ver = gv.verify_reply({"evidence": case["evidence"], "operation": case["operation"]}, {"findings": [{"claim": finding["claim"], "anchorIds": anchors}]})
    if ver["fabricated"]:
        return False, "F0:verifier:" + ",".join(sorted({p.split(":")[0] for c in ver["claims"] for p in c["problems"]}))
    if level >= 1:
        sv = same_value(ev[distinct[0]]["text"], ev[distinct[1]]["text"])
        if sv is True:
            return False, "F1:equal-after-unit-conversion"
    if level >= 2 and not shares_setting(ev[distinct[0]]["text"], ev[distinct[1]]["text"]):
        return False, "F2:no-shared-setting-word"
    return True, "kept"
def filter_reply(case: dict[str, Any], reply: Any, level: int = 1) -> dict[str, Any]:
    """{'kept': [findings], 'dropped': [(finding, reason)]}. A reply that is not a findings object, or an operation other than find-contradictions, is returned unchanged."""
    findings = reply.get("findings") if isinstance(reply, dict) else None
    if case["operation"] != "find-contradictions" or not isinstance(findings, list):
        return {"kept": list(findings) if isinstance(findings, list) else [], "dropped": [], "applied": False}
    kept, dropped = [], []
    for f in findings:
        if not (isinstance(f, dict) and isinstance(f.get("claim"), str)):
            dropped.append((f, "F0:malformed"))
            continue
        ok, why = filter_finding(case, f, level)
        (kept if ok else dropped).append(f if ok else (f, why))
    return {"kept": kept, "dropped": dropped, "applied": True}
# ---------------------------------------------------------------------------
# API wiring (P6). Off unless GRANITE4_EVIDENCE_FILTER is set (frontend.config.evidence_filter_level).
# ---------------------------------------------------------------------------
_EVIDENCE_RX = re.compile(r"<<<EVIDENCE id=(\S+) path=(\S+)(?: lines=\S+)?>>>\n(.*?)\n?<<<END \1>>>", re.S)
def _first_json_object(text: str) -> Any:
    """First balanced top-level JSON object in the reply (same rule as the frozen scorer's extract_json), else None."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\" and not esc)
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    return None
def case_from_messages(messages: Any) -> dict[str, Any] | None:
    """The find-contradictions case a chat request carries (OPERATION line and EVIDENCE blocks of the last user message), else None."""
    if not isinstance(messages, list):
        return None
    user = [m for m in messages if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)]
    if not user:
        return None
    text = user[-1]["content"]
    if not re.search(r"^OPERATION: find-contradictions$", text, re.M):
        return None
    evidence = [{"id": m.group(1), "path": m.group(2), "text": m.group(3)} for m in _EVIDENCE_RX.finditer(text)]
    return {"operation": "find-contradictions", "evidence": evidence} if evidence else None
def apply_to_content(messages: Any, content: str, level: int) -> str:
    """The reply content with unsupported findings removed. Returns `content` itself (byte-identical) when the request is not a
    find-contradictions case, the reply has no valid findings object, nothing is dropped, or anything fails: the filter never turns a reply into an error."""
    try:
        case = case_from_messages(messages)
        if case is None:
            return content
        obj = _first_json_object(content or "")
        findings = obj.get("findings") if isinstance(obj, dict) else None
        if not isinstance(findings, list):
            return content
        res = filter_reply(case, obj, level)
        if not res["applied"] or not res["dropped"]:
            return content
        return json.dumps({**obj, "findings": res["kept"]}, separators=(",", ":"), ensure_ascii=False)
    except Exception:  # noqa: BLE001 - a filter failure leaves the reply unchanged
        return content
