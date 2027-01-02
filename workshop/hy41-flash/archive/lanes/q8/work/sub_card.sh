#!/bin/bash
# One-card card job: new Stage A sub-tile probe + pending fuse_norm probe (both lane q8 proofs).
set -eu
D=/srv/dev-bulk/builds/hy41/q8; K=/srv/dev-bulk/builds/hy41/kexp/hs
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1
"$D/bin/sub_probe" --gpu \
  "$D/hs/plain/vj_kfd_base.hsaco" \
  "$D/hs/q8s_attn/q8s_attn.hsaco" \
  "$D/hs/sub/vj_hy41_q8s_sub.hsaco"
sleep 8
"$D/bin/fuse_probe" --gpu \
  "$D/hs/plain/vj_kfd_base.hsaco" \
  "$D/hs/plain/vj_hy41_step.hsaco" \
  "$K/b1/nb8.hsaco" "$K/b1/nb12.hsaco" "$K/b1/nb24.hsaco" \
  "$D/hs/short/all.hsaco" \
  "$D/hs/q8s_attn/q8s_attn.hsaco" \
  "$D/hs/fuse/fuse.hsaco"
