#!/usr/bin/env bash
cd /opt/granite4-rtx-4070-ti-super/ckpt
date -u +%FT%TZ
for f in model-0000*-of-00004.safetensors; do
  a=$(sha256sum "$f" | cut -d" " -f1); b=$(dd if="$f" iflag=direct bs=16M status=none | sha256sum | cut -d" " -f1)
  echo "$f cache=$a disk=$b $([ "$a" = "$b" ] && echo equal || echo DIFFER)"
done
date -u +%FT%TZ
