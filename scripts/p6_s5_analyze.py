#!/usr/bin/env python3
"""P6 stage 5 analysis (stdlib only; pure parts tested in tests/test_p6_s5.py).
  p6_s5_analyze.py rc RAWDIR OUT.json     root-cause comparisons of docs/p6-protocols/chunked-prefill-rootcause-PROTOCOL-2026-11-30.md
  p6_s5_analyze.py ra RAWDIR OUT.json     addendum RC2 readings
  Qualification (docs/p6-protocols/chunked-prefill-PROTOCOL-2026-11-30.md):
  p6_s5_analyze.py ident IDENT_DIR STAGE1_DIR OUT.json   Q1 and Q2 (arms S3-E S3-P C1024-E C1024-P DEF-E DEF-P; STAGE1_DIR has S3-E.out S3-P.out)
  p6_s5_analyze.py resume RAWDIR OUT.json                Q3a to Q3d
  p6_s5_analyze.py stall RAWDIR OUT.json                 Q4
  p6_s5_analyze.py matrix RAWDIR OUT.json                Q5 (C3/S3, M1 and M3)
  p6_s5_analyze.py faults FAULT_DIR F4_DIR OUT.json [RERUN_DIR]  Q6
  p6_s5_analyze.py reserve GPU_DIR OUT.json              Q8
RAWDIR holds the arm files written by docs/p6-results/chunked/host-scripts/p6_s5_engine.py (<sched>-<config>-<mode>.json)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_1_s1_analyze as s1  # noqa: E402
import p5_1_stage2 as s2  # noqa: E402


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


def _same(a: dict, b: dict) -> tuple[int, list]:
    ids = sorted(set(a) & set(b))
    d = [i for i in ids if a[i] != b[i]]
    return len(ids), d


def ident_verdict(arms: dict[str, dict], stage1: dict[str, dict], interleave: dict[str, int]) -> dict:
    """Q1 and Q2. arms: label -> {id: tokens|error}; stage1: 'E'/'P' -> the committed P5.1 S3 outputs; interleave: arm -> dec events between pf and pfdone."""
    v: dict = {}
    for m in "EP":
        n, d = _same(arms[f"C1024-{m}"], arms[f"S3-{m}"])
        v[f"Q1 C1024-{m} == S3-{m}"] = {"compared": n, "diverged": len(d), "ids": d[:20], "pass": n == 60 and not d}
        n, d = _same(arms[f"DEF-{m}"], stage1[m])
        v[f"Q2 DEF-{m} == Stage1 S3-{m}"] = {"compared": n, "diverged": len(d), "ids": d[:20], "pass": n == 60 and not d}
    for a in ("S3", "C1024"):
        n, d = _same(arms[f"{a}-E"], arms[f"{a}-P"])
        v[f"Q1 {a} EAGLE == plain"] = {"compared": n, "diverged": len(d), "ids": d[:20], "pass": n == 60 and not d}
    for a, c in interleave.items():
        v[f"Q1 interleave {a}"] = {"dec_events_between_pf_and_pfdone": c, "pass": c >= 100}
    v["errors"] = {a: [i for i, t in arms[a].items() if isinstance(t, str)] for a in arms}
    v["all_pass"] = all(x["pass"] for k, x in v.items() if k != "errors") and not any(v["errors"].values())
    return v


def cmd_ident(raw: Path, stage1: Path, out: Path) -> None:
    arms = {n: s1.read_arm(raw / f"{n}.out") for n in ("S3-E", "S3-P", "C1024-E", "C1024-P", "DEF-E", "DEF-P")}
    inter = {}
    for n in ("C1024-E", "C1024-P"):
        ev = s2.parse_sched(open(raw / f"{n}.err"))
        pf = [e["t"] for e in ev if e["ev"] == "pf"]
        done = [e["t"] for e in ev if e["ev"] == "pfdone"]
        inter[n] = len([e for e in ev if e["ev"] == "dec" and min(pf) <= e["t"] <= max(done)]) if pf and done else 0
    st1 = {m: s1.read_arm(stage1 / f"S3-{m}.out") for m in "EP"}
    v = ident_verdict(arms, st1, inter)
    v["exit"] = {n: json.loads((raw / f"{n}.exit.json").read_text()) for n in arms}
    v["all_pass"] = v["all_pass"] and all(x["exit_code"] == 0 for x in v["exit"].values())
    out.write_text(json.dumps(v, indent=1) + "\n")
    print(json.dumps({k: (x.get("pass") if isinstance(x, dict) else x) for k, x in v.items() if k not in ("exit", "errors")}, indent=1))


def resume_verdict(arms: dict[str, dict]) -> dict:
    """Q3a to Q3d from arm documents (each with turn1, turn2, traces, engine_rc)."""
    def D(x, y, turn="turn2"):
        return len(diff_prompts(arms[x], arms[y], turn)) if x in arms and y in arms else None

    v: dict = {"n_conversations": {k: len(a["turn2"]) for k, a in arms.items()}}
    for m in "EP":
        v[f"Q3a off3 {m} turn1 S3 vs C1024 differ"] = D(f"S3-off3-{m}", f"C1024-off3-{m}", "turn1")
        v[f"Q3a off3 {m} turn2 S3 vs C1024 differ"] = D(f"S3-off3-{m}", f"C1024-off3-{m}")
    for a in ("S3", "C1024"):
        v[f"Q3a off3 {a} turn2 EAGLE vs plain differ"] = D(f"{a}-off3-E", f"{a}-off3-P")
    v["Q3a pass"] = all(v[k] == 0 for k in v if k.startswith("Q3a off3"))
    ctrl_p = [D("S3-c3-P", "S3-c2-P"), D("S3-c3-P", "S3-ser-P")]
    ctrl_e = [D("S3-c3-E", "S3-c2-E"), D("S3-c3-E", "S3-ser-E")]
    v["Q3b plain: chunked vs sync differ"] = D("C1024-c3-P", "S3-c3-P")
    v["Q3b plain: controls (c3 vs c2, c3 vs ser)"] = ctrl_p
    v["Q3b pass"] = None not in ctrl_p and v["Q3b plain: chunked vs sync differ"] is not None and v["Q3b plain: chunked vs sync differ"] <= min(ctrl_p)
    v["Q3c serm0 turn2 differ"] = D("S3-serm0-E", "C1024-serm0-E")
    v["Q3c serm0 turn1 differ"] = D("S3-serm0-E", "C1024-serm0-E", "turn1")
    v["Q3c pass"] = v["Q3c serm0 turn2 differ"] == 0 and v["Q3c serm0 turn1 differ"] == 0
    v["Q3d EAGLE: chunked vs sync differ"] = D("C1024-c3-E", "S3-c3-E")
    v["Q3d EAGLE: controls (c3 vs c2, c3 vs ser)"] = ctrl_e
    rel = relation(arms["S3-c3-E"], arms["C1024-c3-E"]) if "C1024-c3-E" in arms else None
    v["Q3d relation table"] = rel["table"] if rel else None
    v["Q3d pass"] = (None not in ctrl_e and v["Q3d EAGLE: chunked vs sync differ"] is not None and v["Q3d EAGLE: chunked vs sync differ"] <= min(ctrl_e)
                     and rel is not None and rel["table"]["differ_and_position_equal"] == 0)
    v["reported EAGLE vs plain, cache on"] = {f"S3-{c}": D(f"S3-{c}-E", f"S3-{c}-P") for c in ("c3", "c2", "ser")}
    v["engine_rc"] = {k: a["engine_rc"] for k, a in arms.items()}
    v["all_pass"] = all(v[k] for k in ("Q3a pass", "Q3b pass", "Q3c pass", "Q3d pass")) and all(rc == 0 for rc in v["engine_rc"].values())
    return v


def cmd_stall(raw: Path, out: Path) -> None:
    r = s2.stall(raw, out.with_name("stall-raw.json"))
    v: dict = {}
    for arm in ("C1024-E", "C1024-P"):
        a = r.get(arm)
        v[f"Q4 {arm} max stall <= 1.0 s in all trials"] = {"per_trial": a["max_gap_s_per_trial"] if a else None, "n": a["n_measured"] if a else 0,
                                                         "pass": bool(a) and a["n_measured"] == 5 and a["all_le_1s"]}
    for arm in ("S3-E", "S3-P"):
        a = r.get(arm)
        mg = a["max_gap_s_per_trial"] if a else []
        v[f"Q4 control {arm} stall >= 5 s in all trials"] = {"per_trial": mg, "pass": bool(mg) and len(mg) == 5 and all(g >= 5.0 for g in mg)}
    v["all_pass"] = all(x["pass"] for x in v.values())
    out.write_text(json.dumps({"verdict": v, "arms": {k: {kk: vv for kk, vv in x.items() if kk != "trials"} for k, x in r.items()}}, indent=1) + "\n")
    print(json.dumps(v, indent=1))


def cmd_matrix(raw: Path, out: Path) -> None:
    m = s2.matrix(raw, out.with_name("matrix-raw.json"), [("C3", "S3")], ref_arm="S3")
    v = s2.verdicts_c(m)
    val = {k: (c["validated"], c["tasks"], c["unreferenced_tasks"]) for k, c in m["cells"].items()}
    v["validation"] = {k: x for k, x in val.items()}
    v["validation_all_100"] = all(a == b and u == 0 for a, b, u in val.values())
    v["all_pass"] = v["all_pass"] and v["validation_all_100"]
    out.write_text(json.dumps({"verdict": v, "ratios": m["ratios"], "cells": m["cells"]}, indent=1) + "\n")
    print(json.dumps({k: x for k, x in v.items() if k != "validation"}, indent=1))


def cmd_faults(fdir: Path, f4dir: Path | None, out: Path, rerun: Path | None = None) -> None:
    res = {}
    for p in sorted(fdir.glob("F*.json")):
        if re.fullmatch(r"F\d\w*", p.stem):
            res[p.stem] = json.loads(p.read_text())
    if rerun is not None:  # tests rerun after a harness fault (README Deviations): the first run is kept under <name>_first_run
        for p in sorted(rerun.glob("F*.json")):
            if re.fullmatch(r"F\d\w*", p.stem):
                if p.stem in res:
                    res[p.stem + "_first_run"] = res[p.stem]
                res[p.stem] = json.loads(p.read_text())
    if f4dir is not None and (f4dir / "F4a.jsonl").exists():
        res["F4"] = s2.f4_verdict(f4dir)
        c = res["F4"]["a"]["cancel_after_close_s"]
        res["F4"]["cancel_within_3s"] = c is not None and c <= 3.0
        res["F4"]["pass"] = bool(res["F4"]["pass"]) and res["F4"]["cancel_within_3s"]
    need = {"F1", "F2e", "F2p", "F3", "F4", "F5", "F5b", "F6r", "F7", "F8"}
    res["missing"] = sorted(need - set(res))
    res["all_pass"] = not res["missing"] and all(v.get("pass") for k, v in res.items() if k not in ("missing", "all_pass") and not k.endswith("_first_run"))
    out.write_text(json.dumps(res, indent=1) + "\n")
    print({k: (v.get("pass") if isinstance(v, dict) else v) for k, v in res.items()})


def cmd_reserve(gpu: Path, out: Path) -> None:
    r = s2.reserve(gpu, out)
    v = {k: x.get("reserve_mib") for k, x in r.items() if k.startswith("C1024") or k.startswith("C3")}
    print(v, "Q8", bool(v) and all(x is not None and x >= 512 for x in v.values()))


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
    a = sys.argv
    if len(a) == 5 and a[1] == "ident":
        cmd_ident(Path(a[2]), Path(a[3]), Path(a[4]))
        return 0
    if len(a) == 4 and a[1] == "resume":
        v = resume_verdict(load(Path(a[2])))
        Path(a[3]).write_text(json.dumps(v, indent=1) + "\n")
        print(json.dumps(v, indent=1))
        return 0
    if len(a) == 4 and a[1] == "stall":
        cmd_stall(Path(a[2]), Path(a[3]))
        return 0
    if len(a) == 4 and a[1] == "matrix":
        cmd_matrix(Path(a[2]), Path(a[3]))
        return 0
    if len(a) in (5, 6) and a[1] == "faults":
        cmd_faults(Path(a[2]), Path(a[3]), Path(a[4]), Path(a[5]) if len(a) == 6 else None)
        return 0
    if len(a) == 4 and a[1] == "reserve":
        cmd_reserve(Path(a[2]), Path(a[3]))
        return 0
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
