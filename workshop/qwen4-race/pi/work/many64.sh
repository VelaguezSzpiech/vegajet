#!/bin/bash
set -eu
while kill -0 3628523 2>/dev/null && ! grep -q ' hc64 PASS ' NOTES.md; do sleep 8; done
grep -q ' hc64 PASS ' NOTES.md
bash run64.sh quad64 lin_attn VERIFY_QUAD 'Group four independent GDN slices per workgroup for many-chat checks' verify_quad
bash run64.sh conv64 lin_attn CONV_MANY 'Select short convolution by per-chat check limit rather than total batch rows' lin_conv_check8
bash run64.sh router64 moe ROUTER_FOLD 'Fold four router logits in one wave reduction for batched checks' router_logits_fold
bash run64.sh tail64 gemv SET_TAIL 'Skip empty token octets in sibling projections of checks with 17 to 24 rows' set_tail
bash run64.sh out64 gemv OUT_TAIL 'Skip empty token octets in output projections of checks with 17 to 24 rows' out_tail
