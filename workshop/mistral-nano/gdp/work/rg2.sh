#!/bin/sh
export LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib
for rg in 3 5 6 7 10 12; do echo "== rg=$rg"; VJ_GDP_RG=$rg ./gdp_gpu_test build-gpu/hsaco/vj_m5n_gdp.hsaco build-gpu/hsaco/vj_gemv_q8_fused.hsaco 8 | grep "TIME M=\|FAIL"; done
