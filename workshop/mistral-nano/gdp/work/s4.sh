#!/bin/sh
export LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib
VJ_GDP_RG=8 exec ./gdp_gpu_test s4.hsaco gh.hsaco ${1:-8}
