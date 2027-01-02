#!/bin/sh
export LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib
for R in 1 2 4; do for rg in 4 8; do echo "== R=$R rg=$rg"; VJ_GDP_RG=$rg VJ_GDP_GEMV_REF=gemv_orig.hsaco ./gdp_gpu_test cur.hsaco gemv_r$R.hsaco 8 | grep "TIME M=\|FAIL\|GEMV M"; done; done
