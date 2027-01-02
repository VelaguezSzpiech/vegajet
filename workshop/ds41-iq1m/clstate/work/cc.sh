#!/bin/bash
# cc.sh SRC NAME [FLAGS]  compile one kernel file of clstate/src into work/b/mod/NAME.hsaco and print resources
W=/srv/dev/projects/ds41-iq1m/clstate; C=/opt/rocm-6.4.1; mkdir -p $W/work/b/mod; O=$W/work/b/mod/$2; S=$1; N=$2; shift 2; cd $W/src; export TMPDIR=$W/work/tmp
nice $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I. -Iinclude "$@" -o $W/work/tmp/$N.b $S 2>&1 | grep -E "error|warning" -A4 | head -60
$C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$W/work/tmp/$N.b --output=$O.hsaco --unbundle || exit 1
$C/lib/llvm/bin/llvm-readelf --notes $O.hsaco | awk '/\.group_segment/{g=$2}/\.name: *vj/{n=$2}/private_segment_fixed/{p=$2}/sgpr_count/{s=$2}/vgpr_count/{print n,"lds",g,"priv",p,"sgpr",s,"vgpr",$2}'
$C/lib/llvm/bin/llvm-readelf -sW $O.hsaco | awk '$4=="FUNC"{print $8,$3,"bytes"}' | sort -u
