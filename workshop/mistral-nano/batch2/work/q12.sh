cd /srv/dev-bulk/builds/m5n/batch2/work
while ! grep -q ^done q11.out; do sleep 3; done
JOBS=6 nice -n 19 sh snap12/tests/m5n_fast_emu/run.sh $PWD/emu12 > emu12.log 2>&1; echo "rc=$?" >> emu12.log
one() { # NAME FILE old new: the one-chat cases with one change
  m=mut_$1; rm -rf $m; cp -r snap12 $m
  python3 - $m/ops/kernels/m5n/$2 "$3" "$4" <<'P' || return
import sys
p,a,b=sys.argv[1:]; s=open(p).read(); assert s.count(a)==1,(a,s.count(a)); open(p,'w').write(s.replace(a,b))
P
  CASES='^2 0 0|^4 1 2|^3 2 1' JOBS=6 nice -n 19 sh $m/tests/m5n_fast_emu/run.sh $PWD/$m/emu > $m.log 2>&1; rc=$?
  echo "$1: rc=$rc $(grep -c comparisons $m.log) runs $(grep -c '^FAIL' $m.log) failures; $(grep '^FAIL' $m.log | sed 's/.*: \([a-z].*\): .*/\1/' | sort | uniq -c | sort -rn | head -4 | tr '\n' ';')"; rm -rf $m
}
one q_item vj_m5n_router_fast.hiph 'a.tokref[l] = l * kItemTok;' 'a.tokref[l] = l;'
one q_lat vj_m5n_up_wide_body.hiph 'if (k->lat_first == e * 256u) mine' 'if (0u == e * 256u) mine'
echo done
