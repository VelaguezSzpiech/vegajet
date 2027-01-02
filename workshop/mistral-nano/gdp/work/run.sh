#!/bin/sh
export LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib
for h in "$@"; do echo "== $h"; ./gdp_gpu_test $h build-gpu/hsaco/vj_gemv_q8_fused.hsaco 8 | grep "TIME step\|TIME chunk\|FAIL\|NO"; done
