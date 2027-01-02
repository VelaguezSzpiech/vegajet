#!/bin/bash
# Bundled card probe for hy41_gu_s64 (GuS64 v4, waitcnt-safe raw_buffer_load_b32 GLC epilogue):
#   - Arm 0 (ctl):   production vj_hy41_gu_row1_* (current grids: 18/45/18/30/45 gps)
#   - Arm 1 (s64):   GuS64 v4 vj_hy41_gu_s64_{23,21,22,16,18,22_18} (768 WGs x 128 thr paired, incl. Mixed L15)
#   - Arm 2 (ctl22): attn 22-gps grid (352 WGs for IQ4_XS/IQ3_S/IQ3_XXS/IQ2_S, 480 for IQ2_XXS)
# Launch once gpuq exits HOLD via:
#   setsid nohup env VJ_LANE=balance /srv/dev/projects/hy41-flash/card.sh \
#     -p hy41_gu_s64 -d "Measure GuS64 v3c paired FP32 Gate+Up across all 5 formats and mixed L15 against ctl and attn 22-gps grid" \
#     gu_s64_b1 -- bash /srv/dev/projects/hy41-flash/balance/work/run_gu_s64_card.sh >/srv/dev/projects/hy41-flash/balance/work/gu_s64_b1.out 2>&1 < /dev/null &
set -euo pipefail
O=/srv/dev-bulk/builds/hy41/balance/lut1
export VJ_CODE_VRAM=1
export VJ_VRAM_KERNARG=1
export REPS=41
"$O/hy41_gu_lut_probe" "$O/mod" --s64 --ctl22 --dry
"$O/hy41_gu_lut_probe" "$O/mod" --s64 --ctl22 --chunks 6 --thr 128 --batch 10
