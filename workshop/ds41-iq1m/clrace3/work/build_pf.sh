#!/bin/bash
# build_pf.sh : kernels of switch flagpeer into work/mod/m18pf (= m17u + two files); the old objects must come out of the changed sources unchanged
set -e; W=/srv/dev/projects/ds41-iq1m/clrace3/work; S=$W/../src; T=$W/tmp/pf; M=$W/mod/m18pf; C=/opt/rocm-6.4.1; B=$C/lib/llvm/bin; export ROCM_PATH=$C TMPDIR=$W/tmp; mkdir -p $T $M
b() { nice -n19 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none $2 -std=c++17 -I$S -I$S/include -o $T/$1.b $S/ops/kernels/$1.hip; $B/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$T/$1.b --output=$T/$1.hsaco --unbundle; rm $T/$1.b; }
P=vj_ds41_iq1m_; b ${P}state -ffp-contract=off; b ${P}prepare_pf -ffp-contract=off; b ${P}post_hc_m6; b ${P}post_y_pf
for n in state post_hc_m6; do cmp $T/$P$n.hsaco $W/mod/m17u/$P$n.hsaco && echo "same object as in m17u: $P$n"; done
rm -f $M/*; ln $W/mod/m17u/*.hsaco $M/; cp $W/mod/m17u/SHA256SUMS $M/SHA256SUMS
for n in prepare_pf post_y_pf; do cp $T/$P$n.hsaco $M/; echo "$(sha256sum < $M/$P$n.hsaco | cut -d' ' -f1) $(stat -c %s $M/$P$n.hsaco) $P$n.hsaco" >> $M/SHA256SUMS
 python3 -B $S/tools/vj_strict_gate.py --max-vgpr 64 --max-lds 32768 --gate-bin-dir $W/../../dspark/work/gatebin --skip-manifest --src $S/ops/kernels/$P$n.hip --kernarg-map $S/ops/kernels/$P$n.kernargs $M/$P$n.hsaco | grep -E "vj_ds41|FAIL|OK|RESULT" | cut -c1-240
 $B/llvm-readelf --notes $M/$P$n.hsaco | grep -E "\.name: +vj|vgpr_count|sgpr_count|spill|group_segment_f|private_segment_f" | tr -s ' \n' ' '; echo; done
(cd $M; awk '{print $1"  "$3}' SHA256SUMS | sha256sum --quiet -c - && echo sums ok)
