#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp PATH=/srv/dev/opt/therock-7.12/llvm/bin:$PATH
d=$1; shift
for k do
 n=vj_ds41_verify_$k; f=$d/$n; flags=''; case $k in dense_v5) flags='-mllvm -disable-machine-licm';; esac
 nice -n15 ../bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I. -I../repo $flags -o tmp/$n.bundle ops/kernels/$n.hip
 rm -f $f.hsaco
 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$n.bundle --output=$f.hsaco --unbundle
 out=$d; if [[ $d == hsaco ]]; then out=isa; fi
 llvm-objdump -d --mcpu=gfx906 $f.hsaco > $out/$n.isa
 size -A $f.hsaco | grep .text
 ../repo/build-gpu/vj_isa_scan $f.hsaco
done
