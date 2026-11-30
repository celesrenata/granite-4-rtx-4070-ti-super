#!/usr/bin/env bash
# Window Qf command: F3 rerun with the harness race fixed (window Qc failed F3 on a read-order race; see README Deviations).
. /root/p6-stage/p6_s5_env.sh
export P6_ISO_REF=$Q/ident/S3-E.out
mkdir -p $Q/faults-f3rerun; cp $Q/faults/refs.json $Q/faults-f3rerun/
$PYB /root/p6-stage/p6_s5_engine.py fault $Q/faults-f3rerun F3
echo "QF DONE $(date -u +%H:%M:%S)"
