#!/bin/bash
# cut2-build.sh   Build decode3/cut2: release mod from draft2/eng31 plus 11 *_cut kernels; engine/replay from w-turbo HEAD.
set -e
R=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41/draft2/eng31; S=/srv/dev-bulk/builds/hy41/decode3/w-turbo; O=/srv/dev-bulk/builds/hy41/decode3/cut2
rm -rf $O && mkdir -p $O/bld $O/obj
cp -a $B/mod $O/mod
mkdir -p $O/cmake && timeout 600 $R/heavy.sh cmake -S $S -B $O/cmake -DVEGAJET_CPU_ONLY=ON >/dev/null
cd $S
for n in vj_hy41_split_last_cut vj_hy41_split_last_t_cut vj_hy41_gu_s64_sl_23_cut vj_hy41_gu_s64_sl_21_cut vj_hy41_gu_s64_sl_18_cut vj_hy41_gu_s64_sl_22_cut vj_hy41_gu_s64_sl_16_cut vj_hy41_gu_s64_sl_22_18_cut vj_hy41_down_sl_23_cut vj_hy41_down_sl_21_cut vj_hy41_down_sl_18_cut; do
  timeout 300 $R/heavy.sh env OUT=$O/bld ONLY=$n bash $S/tools/hy41_ffn_build.sh kernels >/dev/null
  cp $O/bld/mod/$n.hsaco $O/mod/
done
(cd $O/mod && for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
cp /srv/dev-bulk/builds/hy41/draft2/eng19/nx-attn.txt $O/nx-attn.txt
cp /srv/dev-bulk/builds/hy41/draft2/eng19/nx-attn-en3.txt $O/nx-attn-en3.txt
cp /srv/dev-bulk/builds/hy41/draft2/eng19/one-base.txt $O/one-base.txt
python3 -I - <<'PY'
from pathlib import Path
src=Path('/srv/dev-bulk/builds/hy41/draft2/eng19/nx-attn-en3.txt').read_text()
names=['vj_hy41_split_last','vj_hy41_split_last_t']+[f'vj_hy41_gu_s64_sl_{t}' for t in ['23','21','18','22','16','22_18']]+[f'vj_hy41_down_sl_{t}' for t in ['23','21','18']]
toks={n:n+'_cut' for n in names}
out=[]
for line in src.splitlines():
    w=line.split(); w[1]=toks.get(w[1],w[1])
    if len(w)>3 and w[3]!='-': w[3]=','.join(toks.get(x,x) for x in w[3].split(','))
    out.append(' '.join(w))
Path('/srv/dev-bulk/builds/hy41/decode3/cut2/nx-attn-en3-cut.txt').write_text('\n'.join(out)+'\n')
PY
F="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"
timeout 900 $R/heavy.sh bash -c "cd $S && $F -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o && $F -c tests/hy41_replay_kfd.cpp -o $O/obj/kfd_standin.o"
for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do
  timeout 600 $R/heavy.sh bash -c "cd $S && $F -c core/$f.cpp -o $O/obj/$f.o"
done
timeout 300 $R/light.sh bash -c "cd $S && g++ -o $O/hy41_engine $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner,hy41_engine}.o -lpthread -ldl && g++ -o $O/replay $O/obj/hy41_engine.o $O/obj/gguf_reader.o $O/obj/kfd_standin.o -lpthread -ldl"
python3 -I /srv/dev/projects/hy41-flash/pq2/work/tools/modindex.py $O/mod > $O/index-rt.txt
sha256sum $O/hy41_engine $O/replay $O/*.txt
echo CUT2_BUILD_OK
