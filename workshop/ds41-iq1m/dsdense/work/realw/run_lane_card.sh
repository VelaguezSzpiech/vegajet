#!/bin/bash
set -e
D=/srv/dev/projects/ds41-iq1m/dsdense/work
R=$D/realw
BASE=$D/trials/mixm6/mod/vj_ds41_iq1m_dense_m6_f32.hsaco
NEW=$D/lane_final/vj_ds41_iq1m_dense_m6_lane.hsaco
$R/bench_lane_card 0 $BASE $NEW $R/o_b_r0.bin $R/o_b_r0_lane.bin
$R/bench_lane_card 1 $BASE $NEW $R/o_a_r0.bin $R/o_a_r0_lane.bin
$R/bench_lane_card 2 $BASE $NEW $R/q_b_r0_packed.bin $R/q_b_r0_lane.bin
$R/bench_lane_card 3 $BASE $NEW $R/sh_dn_r0.bin $R/sh_dn_r0_lane.bin
$R/bench_lane_card 4 $BASE $NEW $R/sh_gu_gate_r0_packed.bin $R/sh_gu_up_r0_packed.bin $R/sh_gu_gate_r0_lane.bin $R/sh_gu_up_r0_lane.bin
