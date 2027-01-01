#!/bin/bash
# all.sh NAME: all kernels plain (checked) and stamped, all probes, CPU proofs, module folder mod/NAME and stamped objects mod/NAME/st   (through ../../light.sh)
set -e; W=$(dirname $(readlink -f $0)); O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O; mkdir -p $O/mod/$1/st
for k in ${KERNELS:-window sparse index out}; do CHECK=only-registers $W/build.sh $k -DVJ_STAMPS -DVJ_WVGPR=128 | grep REFUSED || true; [ -e $O/vj_hy41_$k.hsaco ] && cp $O/vj_hy41_$k.hsaco $O/mod/$1/st/; $W/build.sh $k; done
for p in ${PROBES-window sparse index out}; do $W/host.sh ${p}_probe; $O/hy41_${p}_probe --cpu; done
[ -n "${NOTIME:-}" ] || $W/time.sh; $W/time.sh mod $1; echo BUILT $1
