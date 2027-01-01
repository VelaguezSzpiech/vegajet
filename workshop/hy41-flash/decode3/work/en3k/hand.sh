#!/bin/bash
# hand.sh   folder for the coordinator: engine, every module of the run, code lists, index lines
B=/srv/dev-bulk/builds/hy41; E=$B/decode3/en3k; S=$B/split9/engg; O=$B/decode3/hand-en3k; mkdir -p $O/mod; cp -fL $E/all/*.hsaco $O/mod/; cp $E/eng/hy41_engine $E/eng/COMMIT $O/
cp $S/pack-base137.txt $S/pack-krow16.txt $S/pack-krow-sp.txt $S/pack-krow-attn.txt $E/pack-krow-en3.txt $O/
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum < $f | cut -c1-64) $(stat -c %s $f) $f"; done > SHA256SUMS)
{ cat $B/decode3/hand-en3/modules.txt; echo "vj_hy41_engram3_rows.hsaco vj_hy41_site_engram_rows_x 224 224"; for k in 2 3 4; do echo "vj_hy41_engram3_rows.hsaco vj_hy41_rows_q8s8s_k$k 160 160"; done; } > $O/modules.txt
sha256sum $O/hy41_engine; wc -l < $O/mod/SHA256SUMS
