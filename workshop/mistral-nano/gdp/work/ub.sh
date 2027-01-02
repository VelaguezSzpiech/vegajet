#!/bin/sh
export LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib
for h in "$@"; do echo "== $h"; VJ_GDP_TIME_ONLY=1 VJ_GDP_RG=8 ./gdp_gpu_test $h g3.hsaco 8 | grep "TIME step" ; done
