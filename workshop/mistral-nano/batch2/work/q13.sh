cd /srv/dev-bulk/builds/m5n/batch2/work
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
L=vj_m5n_lanes_body.hiph; S=vj_m5n_set_wide.hiph; U=vj_m5n_up_wide_body.hiph; m="sh mut11r.sh"
$m s_row $L 'VJ_ROUTER_TOPK(*(const m5n::RouterArgs*)&k->s.router, g * 4u + wave)' 'VJ_ROUTER_TOPK(*(const m5n::RouterArgs*)&k->s.router, wave)'
$m s_x $S 'r.x += first * kMixDim;' ''
$m s_half $S 'first ? g - half : g' 'g'
$m r_tile $U 'MM > 4u ? tile : 0u, v' '0u, v'
$m r_row $U 'tile * 4u + VJ_UNIFORM(slot)' 'VJ_UNIFORM(slot)'
$m r_groups $U 'seg_wg<MM, 16u>(up, tile - tiles,' 'seg_wg<MM, 16u>(up, tile - 1u,'
$m r_m7 vj_m5n_rows8.hip 'fast_m7(const GemvSetFastKA) { set_wide<7u>' 'fast_m7(const GemvSetFastKA) { set_wide<5u>'
$m r_s6 vj_m5n_rows8.hip 'lanes_m6(const Stage2LanesKA) { stage2_lanes<6u>' 'lanes_m6(const Stage2LanesKA) { stage2_lanes<5u>'
echo done
