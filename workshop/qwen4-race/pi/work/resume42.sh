#!/bin/bash
set -eu
while [ ! -s next42.rc ] || [ ! -s up842fix.rc ]; do sleep 10; done
grep -qx 1 chain42.rc && grep -qx 1 next42.rc || exit 1
grep -qx 0 up842fix.rc
for t in emu tp3; do grep -qx 0 up842/test_q4_$t.rc; done
awk '$1~/^vj_q4_prefill_up_q[45]k$/{print; n++; if ($2>40 || $5!=0) bad++} END{exit (n!=2||bad)}' up842fix.log
git -C ../src diff --check
git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> commit -am 'q4: issue eight grouped prefill gate/up pairs in parallel per task tile'
printf '\n- %s up842fix build/strict gate PASS; up842 both emulators PASS, each once. Initial host build failed (duplicate wide), redeclaration fixed; no kernel/test changes for rebuild. E=$W/up842fix/vj_q4_engine compare VJ_Q4_OLD_PREFILL_UP=1.\n' "$(git -C ../src rev-parse --short HEAD)" >> NOTES.md
bash step37.sh down842 '^vj_q4_hc_down_quad8$' 'q4: halve prefill mix-down barriers by staging four activation rows' VJ_Q4_OLD_DOWN8=1
bash step37.sh gdn842 '^vj_q4_gdn_gates$' 'q4: carry the next gate inputs instead of two K vectors across GDN steps' VJ_Q4_OLD_GDN_BATCH=1
bash step37.sh router842 '^vj_q4_router_logits_pair8$' 'q4: reuse each activation across two F32 experts in eight-row routing' VJ_Q4_OLD_ROUTER8=1
bash step42.sh out1642 '^vj_q4_out16_pair$' 'q4: stage partial output projection stripes together across sixteen rows' VJ_Q4_OLD_OUT16=1
bash step42.sh hc442 '^vj_q4_hc_gate_first_m4$' 'q4: queue check residual reads after gates but before the last barrier' VJ_Q4_OLD_GATE4=1
bash step42.sh down442 '^vj_q4_hc_down_quad4$' 'q4: stage three and four check rows together in a dedicated mix-down kernel' VJ_Q4_OLD_DOWN34=1
bash step42.sh verify42 '^vj_q4_verify_gates$' 'q4: overlap gate fetch with check output and stream pending keys via SRD' VJ_Q4_OLD_VERIFY_GDN=1
bash step42.sh plan42 '^vj_q4_router_plan$' 'q4: build grouped expert tasks in the last router group for checks' VJ_Q4_OLD_PLAN=1
bash step42.sh inputs42 '^vj_q4_router_plan$' 'q4: gather known verify inputs during the drafts and validate full PLE keys' VJ_Q4_OLD_INPUTS=1
