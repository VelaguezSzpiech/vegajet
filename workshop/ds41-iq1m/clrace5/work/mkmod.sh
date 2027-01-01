#!/bin/bash
# mkmod.sh NAME: kernel folder = clmega's m15 + the kernels of this branch, each through the gate; prints which old kernels changed
set -e; cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; S=$P/clrace5/src; D=$PWD/mod/$1; mkdir -p $D mod/tmp; C=/opt/rocm-6.4.1; export TMPDIR=$PWD/tmp ROCM_PATH=$C PATH=$C/bin:$C/lib/llvm/bin:$PATH
cp -u $P/clmega/work/mod/m16/*.hsaco $D/
G=$(find gbuild -name vj_hsaco_gate -type f | head -1)
one() { n=$1; src=$2; shift 2; nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I$S -I$S/include "$@" -o mod/tmp/$n.b $S/ops/kernels/$src
 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=mod/tmp/$n.b --output=$D/$n.hsaco --unbundle; $G $D/$n.hsaco | tail -1; }
one vj_ds41_iq1m_p2p_sync_m6 vj_ds41_iq1m_p2p_sync_m6.hip
one vj_ds41_iq1m_dense_row1 vj_ds41_iq1m_dense_row1.hip -DVJ_ROW1_VGPR=64 -DVJ_ROW1_WAVES=4
one vj_ds41_iq1m_dense_row1_list vj_ds41_iq1m_dense_row1.hip -DVJ_ROW1_LIST=1 -DVJ_ROW1_VGPR=64 -DVJ_ROW1_WAVES=4
for t in 19:iq1s 29:iq1m 17:iq2xs; do one vj_ds41_iq1m_down_row1_pub_f32_${t#*:} vj_ds41_iq1m_down_row1.hip -DVJ_DOWN_PUB=1 -DVJ_IQ_TYPE=${t%:*}; done
one chk_down_row1_iq1s vj_ds41_iq1m_down_row1.hip -DVJ_IQ_TYPE=19; cmp $D/chk_down_row1_iq1s.hsaco $D/vj_ds41_iq1m_down_row1_f32_iq1s.hsaco && echo "old Down unchanged"; rm $D/chk_down*
for m in p2p_sync_m6 dense_row1; do for s in $(llvm-readelf -sW $P/clmega/work/mod/m16/vj_ds41_iq1m_$m.hsaco | awk '$4=="FUNC"{print $8}' | sort -u); do
 a=$(llvm-objdump -d --no-show-raw-insn --no-leading-addr --disassemble-symbols=$s $P/clmega/work/mod/m16/vj_ds41_iq1m_$m.hsaco | tail -n +7 | sed 's#//.*##' | md5sum); b=$(llvm-objdump -d --no-show-raw-insn --no-leading-addr --disassemble-symbols=$s $D/vj_ds41_iq1m_$m.hsaco | tail -n +7 | sed 's#//.*##'| md5sum); [ "$a" = "$b" ] && echo "same $s" || echo "CHANGED $s"; done; done
(cd $D; for f in *.hsaco; do echo "$(sha256sum < $f | cut -c1-64) $(stat -c %s $f) $f"; done > SHA256SUMS); wc -l < $D/SHA256SUMS
