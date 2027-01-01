#!/bin/bash
# cc.sh NAME FLAGS...: one module into lut/mod, prints registers
C=/opt/rocm-6.4.1; H=/srv/dev/projects/ds41-iq1m/clrace4; export TMPDIR=$H/work/tmp ROCM_PATH=$C; N=$1; shift; O=$H/work/lut/${MD:-mod}/$N; mkdir -p $H/work/lut/${MD:-mod}
taskset -c 0-8,12-20 nice -n19 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I$H/src -I$H/src/include -DVJ_TL_NAME=$N "$@" -o $O.b $H/src/ops/kernels/vj_ds41_iq1m_tile_lut.hip || exit 1
$C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O.b --output=$O.hsaco --unbundle && rm $O.b
$C/lib/llvm/bin/llvm-readelf --notes $O.hsaco | grep -E 'vgpr_count|sgpr_count|spill|group_seg|private_seg' | tr -d '\n'; echo; $C/lib/llvm/bin/llvm-objdump -d $O.hsaco > $O.s; wc -l < $O.s
cd $H/work/lut/${MD:-mod} && for f in *.hsaco; do echo "$(sha256sum < $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS
