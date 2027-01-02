#!/bin/bash
# made-up logs for second_set.py: one allowed kind, everything else refused
W=/srv/dev/projects/hy41-flash/prefill/work; T=$(mktemp -d ${TMPDIR:-/tmp}/set2.XXXX); export CARDS=$T RAS=$T/RAS.tsv; good=0; bad=0
mk() { cat > $T/$1.log <<L
JUDGE tool way whole rows 64 A1 ok: token after the prompt (pos 129) equal without forcing
JUDGE tool way whole rows 64 A2 FAIL: best tokens changed without forcing 3 at 109,114,121, largest count of the nudges 2
JUDGE tool way whole rows 64 A3 ok: best tokens changed after forcing 0
JUDGE tool way whole rows 64 A4 ok: three cards equal 1
JUDGE   tool way whole rows 64 old rule A (all best tokens equal without forcing, printed only): FAIL
JUDGE   tool way whole rows 64 forced: pos 20 layer 9, left out 3, taken 5; distance 1e-07, limit 2e-07
JUDGE tool way whole rows 64 B ok: all choices equal 1, largest logit difference 0.02 (pos 5) limit 0.0201 | caches 2e-04 (layer 7) limit 3e-04 | keys 1e-04 (layer 7) limit 2e-04
JUDGE tool way whole rows 64 C ok: 1 forced choices, all of them ties 1
JUDGE tool way whole rows 64 D ok: 1 forced choices, at most 9
JUDGE tool way whole rows 64: FAIL
LOCAL tool rows 64: PASS, nearest to its limit 2.4e-06 (x, layer 3), 0.57 of the limit, 0 other choices, all ties 1, 20.3 s
L
[ -z "${2:-}" ] || sed -i "$2" $T/$1.log; printf 'd\t%s\tcard=0,1,2\trows=64\trc=%s\tx\n' $1 ${3:-5} > $RAS; }
is() { local want=$1 what=$2; shift 2; o=$(python3 -B $W/second_set.py "$@" 2>&1); r=$?; if [ $r = $want ]; then good=$((good + 1)); else bad=$((bad + 1)); echo "WRONG $what: rc $r"; fi; echo "  $what -> $o" | cut -c1-170; }
al() { is $1 "$2" allow v13-x 64 tool whole; }
mk v13-x; al 0 "A2 3 against 2"
B='s/ B ok: all choices equal 1, largest logit difference 0.02/ B FAIL: all choices equal 1, largest logit difference'
mk v13-x "s/A2 FAIL/A2 ok/; s/forcing 3 at 109,114,121/forcing 2 at 109,121/; $B 0.0290/"; al 0 "B 1.44 times over"
mk v13-x "$B 0.0290/"; al 1 "A2 and B, both under 1.5"
mk v13-x "s/A2 FAIL/A2 ok/; s/forcing 3 at 109,114,121/forcing 2 at 109,121/; $B 0.0310/"; al 1 "B 1.54 times over"
mk v13-x "s/A2 FAIL/A2 ok/; s/forcing 3 at 109,114,121/forcing 2 at 109,121/; s/caches 2e-04/caches 5e-04/; s/ B ok/ B FAIL/"; al 1 "caches 1.67 times over"
mk v13-x "s/forcing 3 at 109,114,121/forcing 4 at 1,2,3,4/"; al 1 "A2 4 against 2"
mk v13-x "s/nudges 2$/nudges 0/"; al 1 "A2 limit 0"
mk v13-x "s/A2 FAIL/A2 ok/; s/forcing 3 at 109,114,121/forcing 2 at 109,121/; s/caches 2e-04/caches 4e-04/; s/keys 1e-04/keys 2.5e-04/; s/ B ok/ B FAIL/"; al 1 "two limits of B"
mk v13-x "s/A1 ok/A1 FAIL/"; al 1 "last token changed"
mk v13-x "s/A3 ok/A3 FAIL/"; al 1 "token left after forcing (114)"
mk v13-x "s/A4 ok/A4 FAIL/"; al 1 "cards differ"
mk v13-x "s/ C ok/ C FAIL/"; al 1 "no tie"
mk v13-x "s/ D ok/ D FAIL/"; al 1 "too many forced"
mk v13-x "s/ B ok: all choices equal 1/ B FAIL: all choices equal 0/"; al 1 "choices still differ"
mk v13-x "s/A2 FAIL/A2 ok/"; al 1 "nothing failed"
mk v13-x "s/64: FAIL$/64: PASS/"; al 1 "PASS"
mk v13-x "s/64: FAIL$/64: FAIL (nudges not settled)/"; al 1 "nudges not settled"
mk v13-x "s/64: PASS, near/64: FAIL, near/"; al 1 "layer check FAIL"
mk v13-x "s/64: PASS, near/64: GREY, near/"; al 1 "layer check GREY"
mk v13-x '/^LOCAL/d'; al 1 "layer check missing"
mk v13-x '/ D ok/d'; al 1 "log cut off"
mk v13-x "" 1; al 1 "engine stopped, rc 1"
mk v13-x; al 0 "again the plain case"
mk v13-x; is 1 "other size" allow v13-x 128 tool whole
is 1 "other text" allow v13-x 64 de whole
is 1 "other way" allow v13-x 64 tool split
mk v12-x; is 1 "older engine" allow v12-x 64 tool whole
mk v13-x; sed 's/tool way/tool set1 way/; $d' $T/v13-x.log > $T/v14-y.log; echo "SECOND SET tool way whole rows 64: judged once over all sixteen nudges, final" > $T/sec; is 0 "set 1 repeats" same v13-x v14-y 64 tool whole
sed -i 's/difference 0.02 /difference 0.021 /' $T/v14-y.log; is 1 "set 1 has another B" same v13-x v14-y 64 tool whole
sed -i 's/difference 0.021 /difference 0.02 /; s/taken 5/taken 6/' $T/v14-y.log; is 1 "set 1 forces another choice" same v13-x v14-y 64 tool whole
cat $T/sec >> $T/v14-y.log; al 1 "second set already judged"
echo "TEST second_set.py: $good right, $bad wrong"; rm -rf "$T"; [ $bad = 0 ]
