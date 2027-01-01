#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clprefill/work; S=$PWD/../src; D=$PWD/pf1; mkdir -p $D/{obj,mod}; cp prebase/mod/vj_kfd_base.hsaco $D/mod/ 2>/dev/null || cp ../../prefill2/work/b/tp3/mod/vj_kfd_base.hsaco $D/mod/
sed -n '/^#/p' /dev/null
k(){ n=$1; shift; OUT=$D/mod ./hc.sh $n ops/kernels/vj_ds41_iq1m_tile_gemm.hip -DVJ_TG_NAME=$n "$@"; }
while read f ty o K; do for d in 0 32 64; do s=; [ $d = 0 ] || s=_p$d; k vj_ds41_tile_${f}_k$K$s -DVJ_TG_TYPE=$ty -DVJ_TG_OP=$o -DVJ_TG_K=$K -DVJ_TG_PF=$d; done; done <<< "gu_q1_0 41 0 16
gu_iq1s 19 0 16
gu_iq2xs 17 0 16
gu_q5k 1005 0 16
gu_q1_0 41 0 8
gu_iq1s 19 0 8
dn_iq1s 19 1 16" | grep -v 'sgpr_spill_count:0 .*vgpr_spill_count:0'
cd $D/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS; cd $D/..
./gen.sh; I="-I$PWD/gen -I$S -I$S/include -I$S/tools -I/usr/include/libdrm"
for f in tools/../../work/pf1/bench core/kfd_runtime core/gpu_select core/host_preflight core/vram_planner core/grid_planner core/hsaco_bundle core/hsaco_gate; do nice -n19 g++ -std=c++17 -O2 $I -c $S/$f.cpp -o $D/obj/$(basename $f).o || exit 1; done
g++ -o $D/bench $D/obj/*.o -fopenmp -lpthread -ldl && DRY=1 $D/bench $D/mod
