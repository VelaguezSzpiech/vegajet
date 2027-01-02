#!/bin/bash
# sites.sh   sites of the kernel file on the cards (a4884478, module 6ca4e520) against the current one (module 43c7bce1), bit by bit, real weights and rows. Third build: sums in the other direction, must differ.
set -e; S=/srv/dev/projects/hy41-flash/prefill/src; R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/prefill/sites; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; cd $S
for v in old new back; do rm -rf $O/$v; mkdir -p $O/$v; git archive HEAD ops core include | tar x -C $O/$v; done
git show a4884478:ops/kernels/vj_hy41_prefill_attn.hip > $O/old/ops/kernels/vj_hy41_prefill_attn.hip; git show a4884478:ops/kernels/vj_hy41_prefill_common.hiph > $O/old/ops/kernels/vj_hy41_prefill_common.hiph
sed -i 's/for (int i = 0; i < 8; ++i) s += v\[i\];/for (int i = 7; i >= 0; --i) s += v[i];/' $O/back/ops/kernels/vj_hy41_prefill_attn.hip; ! cmp -s $O/back/ops/kernels/vj_hy41_prefill_attn.hip $O/new/ops/kernels/vj_hy41_prefill_attn.hip
grep -c vj_sum128 $O/old/ops/kernels/vj_hy41_prefill_attn.hip || true
for v in old new back; do $R/light.sh /opt/rocm-6.4.1/lib/llvm/bin/clang++ -std=c++20 -O2 -mf16c -mavx2 -w -I$S/tests/hy41_emu -I$O/$v -I$O/$v/ops/kernels $S/tests/test_hy41_prefill_sites.cpp $O/$v/core/gguf_reader.cpp -o $O/$v/sites -fuse-ld=lld; done
for v in old new back; do $R/light.sh timeout 3000 $O/$v/sites $M $O/rows.f32 > $O/$v.txt & done; wait
n=$(grep -c '^site' $O/old.txt); d=$(diff $O/old.txt $O/new.txt | grep -c '^<' || true); b=$(diff $O/old.txt $O/back.txt | grep -c '^<' || true)
echo "SITES old against new: $n cases, $d differ | sums the other way round: $b of $n differ (must be many)"; [ $n = 1008 ] && [ $d = 0 ] && [ $b -gt 500 ] && echo "SITES PASS" || echo "SITES FAIL"
