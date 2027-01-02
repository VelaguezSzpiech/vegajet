#!/bin/bash
# simall.sh   forecasts of base, r3 and bundle, all kernels, one table per arm by simsum.py
cd /srv/dev/projects/hy41-flash/draft/work; P=vj_hy41_draft_; q() { local o=; for k in $1; do o+=${o:+,}$P$k; done; echo $o; }
B=best6+tail3; N=best6+s4+r3+normf+normv+lines+hshare+pickpar+headp
./simset.sh short $N new_s $(q mm3lS4) $(q mm1lS4) $(q shlds2_r3) $(q "headp conf normv normFv normSv silu fuse embed copy append") $(q "q_r3 score_r3 softmax_r3 sum4_r3 value_r3") $(q "ar pickp")
./simset.sh short $B base_s $(q mm7l8p) $(q mm7l) $(q mm1l8) $(q shlds2) $(q "head conf norm silu fuse embed copy append") $(q "q score softmax sum4 value") $(q "ar_cell pick_cell")
./simset.sh long $N new_l $(q "scoreH_r3 sum4H_r3 softmax_r3") $(q append)
./simset.sh long $B base_l $(q "score sum4 softmax") $(q append)
./simset.sh short best6+r3 r3_s $(q mm3l8p) $(q mm3l)
echo SIMDONE
