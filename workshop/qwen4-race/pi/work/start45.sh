#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
while [ ! -s hc45.rc ]; do sleep 8; done
grep -qx 0 hc45.rc
grep 'vj_q4_hc_gate_first ' hc45/build.log
git -C ../src diff --check
git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> commit -am 'q4: issue raw mix residual reads before the final gate barrier'
printf '\n- %s hc45 PASS build, strict gate (24 VGPR, no scratch), both emulators. VJ_Q4_OLD_GATE1=1.\n' "$(git -C ../src rev-parse --short HEAD)" >> NOTES.md
bash step42.sh router45 '^vj_q4_router_wave$' 'q4: keep raw router election on the publishing wave for 256 experts' VJ_Q4_OLD_ROUTER_WAVE=1
