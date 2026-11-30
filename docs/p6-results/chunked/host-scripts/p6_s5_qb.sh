#!/usr/bin/env bash
# Window Qb command (engine level): Q3 resumed-turn arms, n = 24 (variants 0 and 1).
. /root/p6-stage/p6_s5_env.sh
export P6_VARIANTS=0,1
ARMS="S3-c3-E,C1024-c3-E,S3-c3-P,C1024-c3-P,S3-c2-E,S3-c2-P,S3-ser-E,S3-ser-P,S3-off3-E,C1024-off3-E,S3-off3-P,C1024-off3-P,S3-serm0-E,C1024-serm0-E"
$PYB /root/p6-stage/p6_s5_engine.py rc $Q/resume $ARMS
echo "QB DONE $(date -u +%H:%M:%S)"
