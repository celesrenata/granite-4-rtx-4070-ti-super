#!/usr/bin/env bash
# P5.1 Stage 2 W2 diagnostics after W2 (recorded as deviations): repeat RESUME arms (is the synchronous engine reproducible on a resumed
# EAGLE turn?), F6r (F6 with a startable pool), F7c (synchronous control for the F7 resend).
cd /root/p5-1-stage
PYB=/nix/store/jy00n3jp5xj8s40n1fbldmkcr5n7avxc-python3-3.13.15/bin/python3
echo "##### $(date -u +%H:%M:%S) resume-diag"
$PYB p5_1_s2_engine.py resume raw/s2 resume-diag S3-E-r2,S3-E-r3,C1024-E-r2 2>&1 | tail -4
for t in F6r F7c; do echo "##### $(date -u +%H:%M:%S) fault $t"; $PYB p5_1_s2_engine.py fault raw/s2 $t 2>&1 | tail -3; done
echo "DIAG DONE $(date -u +%H:%M:%S)"
