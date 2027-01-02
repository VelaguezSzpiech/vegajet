#!/bin/sh
export LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib
for nh in 8 9 6; do echo "== nh=$nh"; VJ_GDP_RG=8 ./gdp_gpu_test build-gpu/hsaco/vj_m5n_gdp.hsaco build-gpu/hsaco/vj_gemv_q8_fused.hsaco $nh; done
