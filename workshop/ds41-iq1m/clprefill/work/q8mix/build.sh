#!/bin/bash
# build.sh DIR [flags]: the two expert kernels, with registers, spills and vector instructions
cd /srv/dev/projects/ds41-iq1m/clprefill/work; D=$1; shift; mkdir -p $D; C=/opt/rocm-6.4.1; export PATH=$C/bin:$C/lib/llvm/bin:$PATH ROCM_PATH=$C TMPDIR=$PWD/tmp
for p in 41:q1_0 19:iq1s; do n=vj_ds41_tile_gu_${p#*:}_d8; nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -Istg -Istg/include -DVJ_TM_TYPE=${p%:*} -DVJ_TM_NAME=$n "$@" -o $D/$n.b ${SRC:-q8mix/vj_ds41_iq1m_tile_dot_mix.hip} || exit 1
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$D/$n.b --output=$D/$n.hsaco --unbundle; rm $D/$n.b
llvm-readelf --notes $D/$n.hsaco | grep -E "gpr_count|spill|private_segment_fixed|group_segment_fixed" | tr -s ' ' | tr '\n' ' '; echo $n; llvm-objdump -d $D/$n.hsaco > $D/$n.s; done
cp -f q8dot/d/vj_ds41_tile_pack8.hsaco $D/; cd $D; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS
