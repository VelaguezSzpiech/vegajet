cd /srv/dev-bulk/builds/m5n/batch2/work
JOBS=6 nice -n 19 sh ../src/tests/m5n_fast_emu/run.sh $PWD/emu11 > emu11.log 2>&1; echo "rc=$?" >> emu11.log
L=vj_m5n_lanes_body.hiph; S=vj_m5n_set_wide.hiph; U=vj_m5n_up_wide_body.hiph; m="sh mut11r.sh"
$m none $U 'const bool in = t < m;' 'const bool in = t < m;'
$m s_plan $L 'if (!last) return;' 'if (last) return;'
$m s_row $L 'VJ_ROUTER_TOPK(*(const m5n::RouterArgs*)&k->s.router, g * 4u + wave)' 'VJ_ROUTER_TOPK(*(const m5n::RouterArgs*)&k->s.router, wave)'
$m s_x $S 'r.x += first * kMixDim;' ''
$m s_half $S 'first ? g - half : g' 'g'
$m r_tile $U 'MM > 4u ? tile : 0u, v' '0u, v'
$m r_row $U 'tile * 4u + VJ_UNIFORM(slot)' 'VJ_UNIFORM(slot)'
$m r_groups $U 'seg_wg<MM, 16u>(up, tile - tiles,' 'seg_wg<MM, 16u>(up, tile - 1u,'
$m r_m7 vj_m5n_rows8.hip 'fast_m7(const GemvSetFastKA) { set_wide<7u>' 'fast_m7(const GemvSetFastKA) { set_wide<5u>'
$m r_s6 vj_m5n_rows8.hip 'lanes_m6(const Stage2LanesKA) { stage2_lanes<6u>' 'lanes_m6(const Stage2LanesKA) { stage2_lanes<5u>'
echo done
