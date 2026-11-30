#!/usr/bin/env bash
# Page-cache vs on-disk (O_DIRECT) sha256 of every checkpoint shard, read-only. ckpt_check.sh OUT.txt (absolute path). Full hashes.
cd /opt/granite4-rtx-4070-ti-super/ckpt || exit 1
{ date -u +%Y-%m-%dT%H:%M:%SZ
  for f in model-0000*-of-00004.safetensors; do
    a=$(sha256sum "$f" | cut -d' ' -f1); b=$(dd if="$f" iflag=direct bs=16M status=none | sha256sum | cut -d' ' -f1)
    echo "$f cache=$a disk=$b $([ "$a" = "$b" ] && echo equal || echo DIFFER)"
  done; } > "$1"
cat "$1"
