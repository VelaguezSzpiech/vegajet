#!/bin/bash
# path_dec2.sh : hand-overs between the cards whose "it is there" flag lies in another memory than the data (tests/path_check.py): staging set, ship set, ship set with flagpeer, flagbeside, both.
# Recorder of merge-dec1 with the '# mem' lines (as clrace3 audit_dec1/homes.sh); its launches are those of merge-dec2 (lists_dec2.sh).
T=/srv/dev-bulk/builds/ds41-iq1m-clctx; S=$T/dec1; H=$T/tmp/path; export T H TMPDIR=$T/tmp; mkdir -p $H
sed -n '/^p(){/,/^}/p' /srv/dev/projects/ds41-iq1m/clrace3/work/audit_dec1/homes.sh > $H/p.sh; . $H/p.sh; python3 -I $T/path_rules.py $S/tests/test_iq_long_chain.cpp $S/tests/test_iq_step_list.cpp $H/base.cpp && p $H/base.cpp $H/r.cpp
g++ -std=c++17 -O1 -g -fopenmp -fno-access-control -I$T/gbuild-ship/generated -I$S -I$S/tests -I$S/include -I$S/tools -I/usr/include/libdrm -o $H/r $H/r.cpp $T/dec1b/list/backend.o $T/dec1b/list/rest.a -lpthread -ldl 2>&1 | grep -E " error|undefined" | head -3
one(){ f=$H/$1.$2.$3.tsv; env VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_EXPERT_ORDER=1 OMP_NUM_THREADS=1 timeout 400 setarch -R $H/r $T/dec1b/mod $f $1 $2 $4 >/dev/null 2>$f.err || echo "$1 $2 $3 rc=$? $(tail -1 $f.err | cut -c1-200)"
 python3 -I $T/dec1/tests/path_check.py $f > $f.path 2>&1; echo "$1 $2 $3: $(tail -1 $f.path)"; }
export -f one; P=$((1<<61)); B=$((1<<60))
for k in "1200 1" "1200 6" "1047744 1" "1047744 6"; do set -- $k; if [ $2 = 1 ]; then l=$((0x2000df597ffa)); s=$((0x7422000df597ffa)); else l=$((0x20005f5b5ffa)); s=$((0x476228125f5b5ffa)); fi
 [ "$k" != "1200 6" ] || s=$((s&~(1<<53))); for v in "live $l" "ship $s" "peer $((s|P))" "beside $((s|B))" "both $((s|P|B))" "liveboth $((l|P|B))"; do echo "$k $v"; done; done | xargs -P4 -L1 bash -c 'one "$@"' _ | sort -V; echo PATHDONE
