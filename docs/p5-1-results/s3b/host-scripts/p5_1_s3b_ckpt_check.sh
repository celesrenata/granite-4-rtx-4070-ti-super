#!/usr/bin/env bash
# Page-cache vs on-disk sha256 of every checkpoint shard (read-only). Usage: p5_1_s3b_ckpt_check.sh OUT.txt
# Written after W5 phase 4 found shard 1's page-cache copy differing from the disk (see the Stage 3b README).
cd /opt/granite4-rtx-4070-ti-super/ckpt
{ date -u +%Y-%m-%dT%H:%M:%SZ
  for f in model-0000*-of-00004.safetensors; do
    a=$(sha256sum "$f" | cut -c1-16); b=$(dd if="$f" iflag=direct bs=16M status=none | sha256sum | cut -c1-16)
    echo "$f cache=$a disk=$b $([ "$a" = "$b" ] && echo equal || echo DIFFER)"
  done; } > "$1"
cat "$1"
