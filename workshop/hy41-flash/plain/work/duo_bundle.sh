#!/bin/bash
# duo_bundle.sh engine | list   Run-ready folder for @duo and @ram: engine of hy41/plain, modules of synth's real26 plus the new site, code lists of both arms.
set -e; cd /srv/dev/projects/hy41-flash/plain/src; O=/srv/dev-bulk/builds/hy41/plain; R=/srv/dev-bulk/builds/hy41/synth/real26; export OUT=$O/duo; mkdir -p $OUT/mod $OUT/obj
case $1 in
engine) tools/hy41_build.sh gates engine; echo engine done;;
list) cp -u $R/mod/*.hsaco $OUT/mod/; cp $O/mod/site_duo.hsaco $OUT/mod/site4_send64_duo.hsaco
  (cd $OUT/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS; wc -l SHA256SUMS)
  for a in lin duo; do cp $O/l-$a $OUT/; python3 tools/hy41_icache.py $OUT/mod $OUT/l-$a --emit $OUT/pack-$a.raw > $OUT/icache-$a.log
    grep -v "^PACK vj_hy41_split_first2\|^PACK vj_hy41_split_pick2\|^PACK vj_hy41_copy" $OUT/pack-$a.raw > $OUT/body
    { echo "PACK vj_hy41_copy 4 vj_hy41_begin"; cat $OUT/body; echo "PACK vj_hy41_split_first2 612 vj_hy41_split_pick2"; echo "PACK vj_hy41_split_pick2 8 -"; } > $OUT/pack-$a.txt; done
  diff <(sort $OUT/pack-lin.txt) <(sort $R/pack-lin.txt) && echo "list of the base = synth's real26"; grep -h duo $OUT/pack-duo.txt; tail -n 2 $OUT/icache-lin.log $OUT/icache-duo.log;;
esac
