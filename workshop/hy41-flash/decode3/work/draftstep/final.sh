#!/bin/bash
# final.sh   the bundle as a whole: gates, hazards, unit tests, engine, whole step on the CPU, replay of all arms with stops after 1, 2 and 3 slots, replays with false marks
cd /srv/dev/projects/hy41-flash/decode3/work/draftstep; B=/srv/dev-bulk/builds/hy41/decode3; A=best6+s4+r3+normv+normf+headp+q8+hs
L=../../../light.sh; $L ./kbuild.sh skip duo 2>&1 | grep "error\|FAIL\|PASS"; for m in skip duo site; do python3 -B $B/w-early/tools/hy41_hazard_check.py $B/dsite/mod/vj_hy41_draft_$m.hsaco | tail -1; done
$L ./tbuild.sh duo 2>&1 | grep "error\|built"; $L ./tbuild.sh addr real 2>&1 | grep "error\|built"; $L $B/dsite/test_duo; $L $B/dsite/test_addr | tail -1 | cut -c1-110
../../../heavy.sh ./ebuild.sh > ebuild.log 2>&1; echo "ebuild rc=$?"; grep -m3 "error" ebuild.log
(cd $B/dsite/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -Lc %s $f) $f"; done > SHA256SUMS)
for a in site+duo+skip site+duo+skip+wide; do RUN=../../../heavy.sh ./real.sh $A+$a $a | cut -c1-230; grep -h SKIP real-{short,long}-$a.log | cut -c1-110; done
python3 index.py; grep "draft_\(site\|duo\|skip\)" index.txt
. ./arms.sh; F=$T@first8; r() { echo "$S@first8" | sed "s/8hs/8hs$1/"; }; export MODINDEX=$PWD/index.txt
STEPS=300 ./replay.sh final "$P,$T,$F,$(r),$(r j),$(r jk),$(r jkw),$(r jkw)@dmri" > replay-final.out 2>&1; grep -a "address check\|FATAL\|FAKE skip\|MEASURED SKIP\|^rc=\|FAIL\|given" replay-final.log | sed 's/ffn+dense[^ ]*@soon/ARM/' | cut -c1-220
grep -a "MEASURED DRAFT entry\|MEASURED VERIFY" replay-final.log | tail -3 | cut -c1-500
for x in t u c a; do SKIP_LIE=$x STEPS=120 ./replay.sh lie$x "$P,$(r jk)" > /dev/null 2>&1; echo "false mark $x: $(grep -a "FATAL\|^rc=" replay-lie$x.log | tr '\n' ' ' | cut -c1-200)"; done
echo "final done"
