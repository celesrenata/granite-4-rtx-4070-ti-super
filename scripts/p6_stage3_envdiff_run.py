#!/usr/bin/env python3
"""P6 stage 3 section 1: build the p5-1 g1 snapshot and the two envdiffs from the snapshots in docs/p6-results/live-diagnosis/envdiff/ (run from the repo root).
Prints a compact table of every difference."""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_stage3_analyze as s3  # noqa: E402
E = Path("docs/p6-results/live-diagnosis/envdiff")
def main() -> int:
    g = json.loads((E / "p51-g1.config.json").read_text())
    (E / "p51-g1-snapshot.json").write_text(json.dumps({"schema": "p6.stage3.envsnap.v1", "source": "docs/p5-1-results/s4a/raw-w7a2/g1.config.json",
                                                         "env": dict(kv.split("=", 1) for kv in g["env"]), "argv": {"engine_exe": g["engine"]}, "unit": {"engine_sha256": g["engine_sha256"]}}, indent=1) + "\n")
    live = json.loads((E / "live-snapshot.json").read_text())
    for name, other in (("p6-stage-O1", "p6-stage-O1-snapshot.json"), ("p51-g1", "p51-g1-snapshot.json")):
        d = s3.envdiff(live, json.loads((E / other).read_text()))
        (E / f"diff-live-vs-{name}.json").write_text(json.dumps(d, indent=1) + "\n")
        print("==", name)
        for sec, v in d.items():
            if "changed" in v:
                print(f" [{sec}] only live: {sorted(v['only_a'])}\n   only staging: {v['only_b']}\n   changed: {v['changed']}\n   same: {v['same']}")
            else:
                print(f" [{sec}] {v}")
    print(json.dumps({"argv": live["argv"], "unit": live["unit"]}, indent=1))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
