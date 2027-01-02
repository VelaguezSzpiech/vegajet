#!/bin/bash
# lin-engine.sh engine | list      engine: real engine with +lin and its modules (through ../../heavy.sh); list: code lists of both arms (through ../../light.sh)
set -e; S=/srv/dev/projects/hy41-flash/attn/src; R23=/srv/dev-bulk/builds/hy41/synth/real24; export OUT=/srv/dev-bulk/builds/hy41/attn/lin/bundle; mkdir -p $OUT/mod $OUT/obj; cd $S
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside
case $1 in
engine) tools/hy41_build.sh gates engine
  cp -u $R23/mod/*.hsaco $OUT/mod/; cp /srv/dev-bulk/builds/hy41/attn/vj_hy41_lin.hsaco $OUT/mod/
  (cd $OUT/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS; wc -l SHA256SUMS)
  echo engine done ;;
list) g++ -std=c++20 -O2 -w -I. tools/hy41_arm_list.cpp core/gguf_reader.cpp -o $OUT/arm_list
  $OUT/arm_list $C+split_r2@card@send > $OUT/l-base; $OUT/arm_list $C+split_r2@card@lines > $OUT/l-lines; $OUT/arm_list $C+lin+split_r2@card@lines > $OUT/l-lin
  for a in base lines lin; do python3 tools/hy41_icache.py $OUT/mod $OUT/l-$a --emit $OUT/pack-$a.raw > $OUT/icache-$a.log
    grep -v "^PACK vj_hy41_split_first2\|^PACK vj_hy41_split_pick2\|^PACK vj_hy41_copy" $OUT/pack-$a.raw > $OUT/body
    { echo "PACK vj_hy41_copy 4 vj_hy41_begin"; cat $OUT/body; echo "PACK vj_hy41_split_first2 612 vj_hy41_split_pick2"; echo "PACK vj_hy41_split_pick2 8 -"; } > $OUT/pack-$a.txt; done
  diff <(sort $OUT/pack-base.txt) <(sort $R23/pack-base.txt) && diff <(sort $OUT/pack-lines.txt) <(sort $R23/pack-lines.txt) && echo "base and lines lists = the lists of real24"; wc -l $OUT/l-* $OUT/pack-*.txt; grep lin $OUT/pack-lin.txt ;;
esac
