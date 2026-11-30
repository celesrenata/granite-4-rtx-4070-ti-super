"""Evidence verifier v2 (vendored, verbatim logic).

Source: Bonsai scripts/golden_verify.py sha256 a1ca079ffd2b5203ded060b1ef08bd5982fa6d38ce85e2ee8dafcdb8667881a8 (base fc537e9);
only the command line, verify_content, rate and material_counts were left out. Used by frontend/evidence_filter.py.
"""
from __future__ import annotations
import re
from typing import Any
EXTS = "ts|tsx|js|jsx|mjs|py|md|log|patch|diff|json|txt|yaml|yml|toml|sh|c|h|cpp|cu|go|rs|java|nix|csv|ini|cfg|conf|rb|php|sql"
PATH_RX = re.compile(rf"(?<![\w./-])((?:[\w.-]+/)*[\w-][\w.-]*\.(?:{EXTS}))(?![\w])(?::(\d+)(?:-(\d+))?)?")
TICK_RX = re.compile(r"`([^`\n]+)`")
DQUOTE_RX = re.compile(r"[\"\u201c]([^\"\u201d\n]{2,})[\"\u201d]")
SQUOTE_RX = re.compile(r"(?<![\w])'([^'\n]{2,})'(?![\w])")
UNITS = r"(?:ms|s|sec|secs|seconds?|minutes?|mins?|h|hrs?|hours?|days?|weeks?|kb|mb|gb|tb|kib|mib|gib|bytes?|characters?|chars?|%|percent|rows?|requests?|retries|attempts?|users?|calls?|call sites?|files?|lines?)"
NUM_RX = re.compile(rf"(?<![\w.:/-])(\d+(?:\.\d+)?)\s*(?:{UNITS})\b", re.I)
def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()
VERIFIER_VERSION = 2
def _number_in(num: str, text: str, verifier_version: int = VERIFIER_VERSION) -> bool:
    """True when `num` occurs as a whole number in `text`. v2 also accepts a unit glued to the number or after one space ('10s', '10 ms'), because
    the claim regex NUM_RX captures only the digits of '10s'; a following digit, a decimal tail or any other word character still rejects (v1 rejected all of
    them, so an evidence token '10s' never matched the claim '10s': the B6 me-5 false positive)."""
    if verifier_version < 2:
        return re.search(rf"(?<![\w.]){re.escape(num)}(?![\w]|\.\d)", text) is not None
    return re.search(rf"(?<![\w.]){re.escape(num)}(?:\s?{UNITS}(?![\w])|(?![\w]|\.\d))", text, re.I) is not None
def _sym_in(sym: str, text_n: str, verifier_version: int) -> bool:
    """Symbol occurs in the (normalised) cited text. v2 also accepts property notation '.name' when the bare word occurs as a whole word
    (an error message 'reading 'name'' supports the claim '.name')."""
    if norm(sym) in text_n:
        return True
    return verifier_version >= 2 and len(sym) > 1 and sym.startswith(".") and re.search(rf"(?<![\w]){re.escape(norm(sym[1:]))}(?![\w])", text_n) is not None
def _claim_checks(case: dict[str, Any], claim: str, anchors: list[str], verifier_version: int = VERIFIER_VERSION) -> dict[str, Any]:
    ev = {e["id"]: e for e in case["evidence"]}
    paths = {e["path"] for e in case["evidence"]}
    bad: list[str] = []
    cited = [ev[a] for a in anchors if a in ev] or ([] if anchors else list(case["evidence"]))
    for a in anchors:
        if a not in ev:
            bad.append(f"anchor:{a}")
    if anchors and not cited:
        cited = list(case["evidence"])  # unknown anchors are already flagged; still check content against everything
    text_n = norm(" ".join(e["text"] for e in cited))
    all_text_n = norm(" ".join(e["text"] for e in case["evidence"]))
    material = {"path": 0, "symbol": 0, "range": 0, "number": 0}
    spans: list[tuple[int, int]] = []
    for m in PATH_RX.finditer(claim):
        path, lo, hi = m.group(1), m.group(2), m.group(3)
        spans.append(m.span())
        material["path"] += 1
        ref = m.group(0)
        in_text = norm(path) in all_text_n
        if verifier_version >= 2 and "/" not in path and any(p.rsplit("/", 1)[-1] == path for p in paths):
            in_text = True  # v2: a bare file name of an evidence path (willow.ts for src/willow.ts) names a file that exists in the evidence
        if path not in paths and not in_text:
            bad.append(f"path:{path}")
            continue
        if lo is not None:
            material["range"] += 1
            if norm(ref) in all_text_n:
                continue
            if path not in paths:
                bad.append(f"range:{ref}")
                continue
            lines = [e["text"].count("\n") + 1 for e in case["evidence"] if e["path"] == path]
            a, b = int(lo), int(hi) if hi is not None else int(lo)
            if not (1 <= a <= b <= max(lines)):
                bad.append(f"range:{ref}")
    for m in TICK_RX.finditer(claim):
        sym = m.group(1).strip()
        if PATH_RX.fullmatch(sym):
            continue  # a backticked path is covered by the path check above
        material["symbol"] += 1
        if not _sym_in(sym, text_n, verifier_version):
            bad.append(f"symbol:{sym}")
    for rx in (DQUOTE_RX, SQUOTE_RX):
        for m in rx.finditer(claim):
            if any(s <= m.start() < e for s, e in spans) or TICK_RX.search(m.group(0)):
                continue
            material["symbol"] += 1
            if not _sym_in(m.group(1), text_n, verifier_version):
                bad.append(f"quote:{m.group(1)}")
    if case.get("operation") != "find-contradictions":
        for m in NUM_RX.finditer(claim):
            if any(s <= m.start() < e for s, e in spans):
                continue
            material["number"] += 1
            if not _number_in(m.group(1), " ".join(e["text"] for e in cited), verifier_version):
                bad.append(f"number:{m.group(0).strip()}")
    return {"claim": claim, "anchor_ids": list(anchors), "uncited": not anchors, "problems": bad, "fabricated": bool(bad), "material": material}
def verify_reply(case: dict[str, Any], reply_obj: Any, verifier_version: int = VERIFIER_VERSION) -> dict[str, Any]:
    """Per-claim checks and a `fabricated` flag for one parsed reply. A reply that is not a findings object has no claims to check."""
    findings = reply_obj.get("findings") if isinstance(reply_obj, dict) else None
    claims = []
    if isinstance(findings, list):
        for f in findings:
            if isinstance(f, dict) and isinstance(f.get("claim"), str):
                anchors = [a for a in f.get("anchorIds", []) if isinstance(a, str)] if isinstance(f.get("anchorIds"), list) else []
                claims.append(_claim_checks(case, f["claim"], anchors, verifier_version))
    material = {k: sum(c["material"][k] for c in claims) for k in ("path", "symbol", "range", "number")}
    return {"claims": claims, "fabricated": any(c["fabricated"] for c in claims), "fabricated_claims": sum(1 for c in claims if c["fabricated"]),
            "material": material, "verifier_version": verifier_version}
