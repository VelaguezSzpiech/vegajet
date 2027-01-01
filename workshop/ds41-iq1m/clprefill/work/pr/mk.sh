#!/bin/bash
# sh/mk.sh NAME XS OUT [FLAGS]: share.hip as module of the same name in folder OUT
cd /srv/dev/projects/ds41-iq1m/clprefill/work; C=/opt/rocm-6.4.1; export ROCM_PATH=$C TMPDIR=$PWD/tmp PATH=$C/bin:$C/lib/llvm/bin:$PATH; n=vj_ds41_tile_$1${SUF}; xs=$2; o=$3; shift 3; mkdir -p $o
nice -n19 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I${TREE:-../src} -I${TREE:-../src}/include -DVJ_TG_XS=$xs -DVJ_TG_NAME=$n "$@" -o tmp/$n.sb ${SRC:-sh/share.hip} || exit 1
$C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$n.sb --output=$o/$n.hsaco --unbundle || exit 1
cp -L pre36/mod/vj_kfd_base.hsaco $o/
pre36/bin/vj_hsaco_gate $o/$n.hsaco && echo "gate ok"; $C/lib/llvm/bin/llvm-readelf --notes $o/$n.hsaco | grep -E "gpr_count|spill|group_segment|kernarg_segment_size"
(cd $o; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
$C/lib/llvm/bin/llvm-objdump -d --mcpu=gfx906 $o/$n.hsaco > $o/$n.s; awk '{print $1}' $o/$n.s | sort | uniq -c | sort -rn | head -24 | tr '\n' ';'
