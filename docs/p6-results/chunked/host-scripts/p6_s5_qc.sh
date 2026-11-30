#!/usr/bin/env bash
# Window Qc command (engine level): fault tests F1 F2e F2p F3 F5 F5b F6r F7 F8 (needs ident/S3-E.out from window Qa).
. /root/p6-stage/p6_s5_env.sh
export P6_ISO_REF=$Q/ident/S3-E.out
$PYB /root/p6-stage/p6_s5_engine.py refs $Q/faults
for t in F1 F2e F2p F3 F5 F5b F6r F7 F8; do
  echo "##### $(date -u +%H:%M:%S) fault $t"
  $PYB /root/p6-stage/p6_s5_engine.py fault $Q/faults $t 2>&1 | tail -3
done
echo "QC DONE $(date -u +%H:%M:%S)"
