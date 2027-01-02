#!/bin/bash
# simall2.sh   what the card run still needs first: long kernels of the bundle and the 3-row products without s4; then the base
cd /srv/dev/projects/hy41-flash/draft/work; P=vj_hy41_draft_; q() { local o=; for k in $1; do o+=${o:+,}$P$k; done; echo $o; }
N=best6+s4+r3+normf+normv+lines+hshare+pickpar+headp; B=best6+tail3
./simset.sh long $N new_l $(q "scoreH_r3 sum4H_r3 softmax_r3") $(q append) &
./simset.sh short best6+r3 r3_s $(q mm3l8p) $(q mm3l) &
./simset.sh short best6+s4+r3+lines lines_s $(q "ar pick normS") &
wait; echo NEEDED
./simset.sh long $B base_l $(q "score sum4 softmax") $(q append) &
./simset.sh short $B base_s $(q mm1l8) $(q shlds2) $(q "head conf norm silu fuse embed copy append") $(q "q score softmax sum4 value") $(q "ar_cell pick_cell")
wait; echo SIMDONE
