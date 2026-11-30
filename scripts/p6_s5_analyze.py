#!/usr/bin/env python3
"""P6 stage 5 analysis (stdlib only; pure parts tested in tests/test_p6_s5.py).
  p6_s5_analyze.py rc RAWDIR OUT.json     root-cause comparisons of docs/p6-protocols/chunked-prefill-rootcause-PROTOCOL-2026-11-30.md
RAWDIR holds the arm files written by docs/p6-results/chunked/host-scripts/p6_s5_engine.py (<sched>-<config>-<mode>.json)."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def diff_prompts(a: dict, b: dict, turn: str) -> list[int]:
    """Prompt indices whose `turn` tokens differ between two arm documents (an error string counts as a difference)."""
    return sorted(int(i) for i in a[turn] if a[turn][i] != b[turn].get(i))


def trace_field(doc: dict, idx: int, turn: str, field: str):
    t = (doc["traces"].get(str(idx)) or {}).get(turn) or {}
    return t.get(field)


def relation(a: dict, b: dict, fields=("target_prefix_matched", "eagle_written_before", "eagle_resume_position")) -> dict:
    """Per second turn: do the two arms differ in tokens, and in each trace field (R3 of the root-cause protocol)."""
    rows = {}
    for i in a["turn2"]:
        rows[int(i)] = {"tokens_differ": a["turn2"][i] != b["turn2"].get(i),
                        **{f: [trace_field(a, int(i), "t2", f), trace_field(b, int(i), "t2", f)] for f in fields}}
    both = {"differ_and_position_differs": 0, "differ_and_position_equal": 0, "equal_and_position_differs": 0, "equal_and_position_equal": 0}
    for r in rows.values():
        pos_diff = r["eagle_resume_position"][0] != r["eagle_resume_position"][1]
        both[("differ" if r["tokens_differ"] else "equal") + "_and_position_" + ("differs" if pos_diff else "equal")] += 1
    return {"per_prompt": rows, "table": both}


def load(raw: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted(raw.glob("*-*-[EP].json"))}


def cmd_rc(raw: Path, out: Path) -> None:
    arms = load(raw)
    res: dict = {"arms": sorted(arms), "engine_rc": {k: v["engine_rc"] for k, v in arms.items()}}

    def D(x: str, y: str, turn: str = "turn2"):
        if x not in arms or y not in arms:
            return None
        d = diff_prompts(arms[x], arms[y], turn)
        return {"n_differ": len(d), "prompts": d, "of": len(arms[x][turn])}

    comps: dict = {}
    for m in "EP":
        comps[f"R0 T1 S3-c3 vs C1024-c3 {m}"] = D(f"S3-c3-{m}", f"C1024-c3-{m}", "turn1")
        comps[f"R0 D S3-c3 vs S3-c3r {m}"] = D(f"S3-c3-{m}", f"S3-c3r-{m}")
        comps[f"R1 D S3-ser vs C1024-ser {m}"] = D(f"S3-ser-{m}", f"C1024-ser-{m}")
        comps[f"R2 D S3-c3 vs C1024-c3 {m}"] = D(f"S3-c3-{m}", f"C1024-c3-{m}")
        comps[f"R2 control D S3-c3 vs S3-c2 {m}"] = D(f"S3-c3-{m}", f"S3-c2-{m}")
        comps[f"R2 control D S3-c3 vs S3-ser {m}"] = D(f"S3-c3-{m}", f"S3-ser-{m}")
        comps[f"R2 control D S3-c2 vs S3-ser {m}"] = D(f"S3-c2-{m}", f"S3-ser-{m}")
        comps[f"R2 control D C1024-c3 vs C1024-ser {m}"] = D(f"C1024-c3-{m}", f"C1024-ser-{m}")
        comps[f"R4 D S3-off3 vs C1024-off3 {m}"] = D(f"S3-off3-{m}", f"C1024-off3-{m}")
    for cfg in ("ser", "c3", "off3"):
        comps[f"R5 D EAGLE vs plain S3-{cfg}"] = D(f"S3-{cfg}-E", f"S3-{cfg}-P")
        comps[f"R5 D EAGLE vs plain C1024-{cfg}"] = D(f"C1024-{cfg}-E", f"C1024-{cfg}-P")
    res["comparisons"] = comps
    rel = {}
    for x, y in (("S3-c3-E", "C1024-c3-E"), ("S3-c3-E", "S3-c2-E"), ("S3-c3-E", "S3-ser-E"), ("S3-ser-E", "C1024-ser-E")):
        if x in arms and y in arms:
            rel[f"R3 {x} vs {y}"] = relation(arms[x], arms[y])
    res["R3"] = rel
    out.write_text(json.dumps(res, indent=1) + "\n")
    for k, v in comps.items():
        print(f"{k}: {None if v is None else str(v['n_differ']) + '/' + str(v['of']) + ' ' + str(v['prompts'])}")
    for k, v in rel.items():
        print(k, v["table"])


def cmd_ra(raw: Path, out: Path) -> None:
    """Addendum RC2 readings RA1 to RA3 (docs/p6-protocols/chunked-prefill-rootcause-ADDENDUM-2026-11-30.md)."""
    arms = load(raw)
    res: dict = {"arms": sorted(arms), "engine_rc": {k: v["engine_rc"] for k, v in arms.items()}}

    def D(x: str, y: str, turn: str = "turn2"):
        if x not in arms or y not in arms:
            return None
        d = diff_prompts(arms[x], arms[y], turn)
        return {"n_differ": len(d), "prompts": d, "of": len(arms[x][turn])}

    def rounds_differ(x: str, y: str) -> list[int]:
        return sorted(int(i) for i in arms[x]["traces"]
                      if trace_field(arms[x], int(i), "t1", "eagle_rounds") != trace_field(arms[y], int(i), "t1", "eagle_rounds"))

    res["RA1"] = {"D S3-serm0 vs C1024-serm0 (turn2)": D("S3-serm0-E", "C1024-serm0-E"),
                  "D S3-serm0 vs S3-serrm0 (turn2)": D("S3-serm0-E", "S3-serrm0-E"),
                  "T1 S3-serm0 vs C1024-serm0": D("S3-serm0-E", "C1024-serm0-E", "turn1")}
    res["RA2"] = {"turn1 eagle_rounds differ S3-ser vs S3-serr": rounds_differ("S3-ser-E", "S3-serr-E") if "S3-serr-E" in arms else None,
                  "turn1 eagle_rounds differ C1024-ser vs C1024-serr": rounds_differ("C1024-ser-E", "C1024-serr-E") if "C1024-serr-E" in arms else None,
                  "turn1 eagle_rounds differ S3-ser vs C1024-ser": rounds_differ("S3-ser-E", "C1024-ser-E") if "C1024-ser-E" in arms else None,
                  "D S3-ser vs S3-serr (turn2)": D("S3-ser-E", "S3-serr-E"),
                  "D C1024-ser vs C1024-serr (turn2)": D("C1024-ser-E", "C1024-serr-E"),
                  "D S3-ser vs C1024-ser (turn2)": D("S3-ser-E", "C1024-ser-E")}
    res["RA3"] = {"D S3-c3m0 vs C1024-c3m0 (turn2)": D("S3-c3m0-E", "C1024-c3m0-E"),
                  "T1 S3-c3m0 vs C1024-c3m0": D("S3-c3m0-E", "C1024-c3m0-E", "turn1"),
                  "relation": relation(arms["S3-c3m0-E"], arms["C1024-c3m0-E"])["table"] if "C1024-c3m0-E" in arms else None}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("RA1", "RA2", "RA3")}, indent=1))


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "ra":
        cmd_ra(Path(sys.argv[2]), Path(sys.argv[3]))
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "rc":
        cmd_rc(Path(sys.argv[2]), Path(sys.argv[3]))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
