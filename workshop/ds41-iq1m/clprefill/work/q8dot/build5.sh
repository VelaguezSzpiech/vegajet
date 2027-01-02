#!/bin/bash
# build.sh DIR [flags]: the three kernels to .hsaco, with registers and spills
cd /srv/dev/projects/ds41-iq1m/clprefill/work; D=$1; shift; mkdir -p $D; C=/opt/rocm-6.4.1; export PATH=$C/bin:$C/lib/llvm/bin:$PATH ROCM_PATH=$C TMPDIR=$PWD/tmp
for p in 0:pack8 1:q5d 2:q5d_cut 3:q5d_gu 4:q5d_dn; do n=vj_ds41_tile_${p#*:}; nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -Istg -Istg/include -DVJ_TD_PART=${p%:*} "$@" -o $D/$n.b stg/ops/kernels/vj_ds41_iq1m_tile_dot.hip || exit 1
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$D/$n.b --output=$D/$n.hsaco --unbundle; rm $D/$n.b
llvm-readelf --notes $D/$n.hsaco | grep -E "gpr_count|spill|private_segment_fixed|group_segment_fixed" | tr -s ' ' | tr '\n' ' '; echo $n; llvm-objdump -d $D/$n.hsaco > $D/$n.s; done
cd $D; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS
