#!/bin/bash
# checks finished lane commits without a model: proof gate, cherry-pick onto overnight/staging, build, whole step against staging (two alternating
# pairs), exact check at 16 and 1200, all with --no-fallback. Only a faster and exact state is kept. Never touches iq1m/main.
R=/srv/dev/projects/ds41-iq1m; O=$R/main/work/overnight; W=$R/main/work; ST=$W/staging; cd $R; mkdir -p $O/tried
G="git -C $ST -c user.name=VegaJet_Coordinator -c user.email=vegajet@local"; C=$W/cards; rep(){ echo "- $(date '+%H:%M') $*" >> OVERNIGHT_REPORT.md; }
med(){ grep -a "SPREAD m=$2 " $C/$1.log | sed -E 's/.*median=([0-9.]+).*/\1/'; }
run(){ bash $W/step/run.sh "$@" >/dev/null 2>&1; }
ab="16 VJ_IQ_SWEEP_REPS=21"; x12="1200 VJ_IQ_EXACT=1 VJ_IQ_PAUSE_SEC=45"
base(){ B=ov_$($G rev-parse --short HEAD); [ -s $W/step/$B/commit ] || SRC=$ST bash $W/step/build.sh $B >/dev/null 2>&1; [ -s $W/step/$B/commit ] || return 1
  [ -n "$(med $B-1200 1 2>/dev/null)" ] || { rm -f $C/$B-1200.log; run $B $B-1200 $x12; }; }
while :; do [ -e $O/PAUSED ] && exit; worked=
 for l in ${LANES:-flow attn csa experts xdown}; do
  h=$(git -C $l/src rev-parse HEAD); [ -e $O/tried/$l.$h ] && continue
  L=$(git -C $l/src rev-list --reverse --no-merges iq1m/main..$h); [ -n "$L" ] || continue
  todo=; for c in $L; do grep -qx $c $O/taken 2>/dev/null || todo="$todo $c"; done; [ -n "$todo" ] || continue
  worked=1; echo > $O/tried/$l.$h; s=${h:0:8}; note(){ echo "- COORDINATOR (overnight check) $(date '+%H:%M') $s: $*" >> $l/work/INBOX.md; }
  g=$(TMPDIR=$W/gtmp timeout 300 python3 -B gate/merge_gate.py $l/src iq1m/main $h 2>&1) || { note "proof gate FAIL: $(echo "$g" | grep -A2 FAIL | head -4 | tr '\n' ' ' | cut -c1-500)"; continue; }
  $G fetch -q $R/$l/src $h; old=$($G rev-parse HEAD)
  if ! $G cherry-pick --keep-redundant-commits $todo >/dev/null 2>&1; then f=$($G diff --name-only --diff-filter=U | tr '\n' ' '); $G cherry-pick --abort; note "does not apply to overnight/staging ($f). Fetch it: git fetch $ST HEAD, cherry-pick your commits onto it on your branch, resolve, commit."; continue; fi
  new=$($G rev-parse --short HEAD); $G checkout -q --detach; $G branch -qf overnight/staging $old; N=ov_$new
  SRC=$ST bash $W/step/build.sh $N > $O/build-$N.log 2>&1; ok=$?; $G checkout -q overnight/staging; base || { rep "staging build failed"; exit 1; }
  [ $ok = 0 ] && [ -s $W/step/$N/commit ] || { note "whole engine does not build: $(grep -hE ' error|FAIL|STOPPED' $O/build-$N.log $W/step/$N/obj/*.err 2>/dev/null | head -3 | cut -c1-300)"; continue; }
  for p in 1 2; do rm -f $C/$N-$B-$p.log $C/$B-$N-$p.log; run $B $B-$N-$p $ab; run $N $N-$B-$p $ab; done
  v=$(python3 - "$(for p in 1 2; do for m in 1 6; do echo -n "$(med $B-$N-$p $m) $(med $N-$B-$p $m) "; done; done)" <<'P'
import sys
x=[float(v) for v in sys.argv[1].split()]
if len(x)!=8: print('INCOMPLETE',x); sys.exit()
b1,n1,b6,n6,c1,o1,c6,o6=x; g=lambda a,b:(a-b)/a*100
A,B=(g(b1,n1),g(c1,o1)),(g(b6,n6),g(c6,o6)); t=f'pos16 one row {(b1+c1)/2:.2f} -> {(n1+o1)/2:.2f} ms, six rows {(b6+c6)/2:.2f} -> {(n6+o6)/2:.2f} ms'
print(('FASTER ' if (min(A)>=.5 or min(B)>=.5) and sum(A)/2>-.5 and sum(B)/2>-.5 else 'NOT-FASTER ')+t)
P
)
  case "$v" in FASTER*) ;; *) note "$v; stays out. Logs: main/work/cards/$N-$B-1.log and -2.log"; [[ $v = INCOMPLETE* ]] && rep "$l $s: measurement incomplete, see INBOX"; continue;; esac
  rm -f $C/$N-x16.log $C/$N-1200.log; run $N $N-x16 16 VJ_IQ_EXACT=1; run $N $N-1200 $x12
  p16=$(grep -ac 'EXACT .* PASS' $C/$N-x16.log); p12=$(grep -ac 'EXACT .* PASS' $C/$N-1200.log); bad=$(grep -ahE 'EXACT .*FAIL|NO-FALLBACK' $C/$N-x16.log $C/$N-1200.log | head -1)
  t="pos1200 one row $(med $B-1200 1) -> $(med $N-1200 1) ms, six rows $(med $B-1200 6) -> $(med $N-1200 6) ms"
  slow=$(python3 -c "import sys; a,b,c,d=map(float,sys.argv[1:]); print(int(b>a*1.01 or d>c*1.01))" $(med $B-1200 1) $(med $N-1200 1) $(med $B-1200 6) $(med $N-1200 6) 2>/dev/null || echo 1)
  if [ "$p16" = 5 ] && [ "$p12" -ge 1 ] && [ -z "$bad" ] && [ $slow = 0 ]; then $G merge -q --ff-only $new && for c in $todo; do echo $c >> $O/taken; done
    rep "WIN $l $s, --no-fallback, exact 16 and 1200 PASS: ${v#FASTER }; $t; staging $new"; note "ACCEPTED into overnight/staging: $v; $t"
  else note "not accepted: exact 16 $p16/5, exact 1200 $p12, slower at 1200: $slow; $t $bad"; rep "$l $s faster at 16 but refused: exact $p16/5 and $p12/1, slower at 1200=$slow; $t"; fi
 done
 [ -n "$ONCE" ] && exit; [ -n "$worked" ] || sleep 300; done
