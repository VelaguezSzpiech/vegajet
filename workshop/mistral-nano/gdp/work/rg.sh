#!/bin/sh
export LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib
for rg in 1 2 4 8 16; do echo "== rg=$rg"; VJ_GDP_RG=$rg ./gdp_gpu_test cur.hsaco build-gpu/hsaco/vj_gemv_q8_fused.hsaco 8 | grep "TIME M=\|FAIL"; done
