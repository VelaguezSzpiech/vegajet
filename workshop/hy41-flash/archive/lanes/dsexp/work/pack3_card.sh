#!/bin/bash
# pack3_card.sh: all AHEAD 0/1/2 arms for small formats in one clean card process.
set -eu
B1=/srv/dev-bulk/builds/hy41/dsexp/pack1/hs
B2=/srv/dev-bulk/builds/hy41/dsexp/pack2/hs
B3=/srv/dev-bulk/builds/hy41/dsexp/pack3/hs
BASE=/srv/dev-bulk/builds/hy41/dsexp/pack1/base/vj_kfd_base.hsaco
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 HY41_BASE=$BASE
probe=/srv/dev-bulk/builds/hy41/dsexp/pack1/bin/hy41_exp_probe
arms=""
add() { [ -z "$arms" ] || arms="$arms,"; arms="$arms$1"; }
# fmt 22 IQ2_S gate/up: AHEAD 1 (non-dict, dict), AHEAD 2 (non-dict, dict), AHEAD 0 (non-dict, dict)
add "c1:$B1/c1/gu22.hsaco:vj_hy41_gu_row1_iq2s:22:0"
add "d1:$B1/d1/gu22d.hsaco:vj_hy41_gu_row1_iq2s:22:0"
add "a2c1:$B2/a2_gu22/gu22.hsaco:vj_hy41_gu_row1_iq2s:22:0"
add "a2d1:$B2/a2_gu22d/gu22d.hsaco:vj_hy41_gu_row1_iq2s:22:0"
add "a0c1:$B3/a2_gu22/gu22.hsaco:vj_hy41_gu_row1_iq2s:22:0"
add "a0d1:$B3/a2_gu22d/gu22d.hsaco:vj_hy41_gu_row1_iq2s:22:0"
# fmt 16 IQ2_XXS gate/up
add "c1:$B1/c1/gu16.hsaco:vj_hy41_gu_row1_iq2xxs:16:0"
add "a2c1:$B2/a2_gu16/gu16.hsaco:vj_hy41_gu_row1_iq2xxs:16:0"
add "a0c1:$B3/a2_gu16/gu16.hsaco:vj_hy41_gu_row1_iq2xxs:16:0"
# fmt 18 IQ3_XXS gate/up
add "c1:$B1/c1/gu18.hsaco:vj_hy41_gu_row1_iq3xxs:18:0"
add "a2c1:$B2/a2_gu18/gu18.hsaco:vj_hy41_gu_row1_iq3xxs:18:0"
add "a0c1:$B3/a2_gu18/gu18.hsaco:vj_hy41_gu_row1_iq3xxs:18:0"
# fmt 18 IQ3_XXS down
add "c1:$B1/c1/down18.hsaco:vj_hy41_down_row1_iq3xxs:18:1"
add "a2c1:$B2/a2_down18/down18.hsaco:vj_hy41_down_row1_iq3xxs:18:1"
add "a0c1:$B3/a2_down18/down18.hsaco:vj_hy41_down_row1_iq3xxs:18:1"
"$probe" --gpu "$arms"
