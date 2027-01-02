#!/bin/bash
set -eu
B1=/srv/dev-bulk/builds/hy41/dsexp/pack1/hs
B4=/srv/dev-bulk/builds/hy41/dsexp/pack4/hs
B7=/srv/dev-bulk/builds/hy41/dsexp/pack7/hs
BASE=/srv/dev-bulk/builds/hy41/dsexp/pack1/base/vj_kfd_base.hsaco
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 HY41_BASE=$BASE
probe=/srv/dev-bulk/builds/hy41/dsexp/pack1/bin/hy41_exp_probe
arms=""
add() { [ -z "$arms" ] || arms="$arms,"; arms="$arms$1"; }
# IQ4_XS gate/up and down
add "ctl23g:$B4/ctlg23/iq4xs.hsaco:vj_hy41_gu_row1_iq4xs:23:0"
add "low23g:$B7/gu23/iq4xs.hsaco:vj_hy41_gu_row1_iq4xs:23:0"
add "ctl23d:$B4/ctld23/down23.hsaco:vj_hy41_down_row1_iq4xs:23:1"
add "low23d:$B7/down23/down23.hsaco:vj_hy41_down_row1_iq4xs:23:1"
# IQ3_XXS gate/up and down
add "ctl18g:$B1/c1/gu18.hsaco:vj_hy41_gu_row1_iq3xxs:18:0"
add "low18g:$B7/gu18/iq3xxs.hsaco:vj_hy41_gu_row1_iq3xxs:18:0"
add "ctl18d:$B1/c1/down18.hsaco:vj_hy41_down_row1_iq3xxs:18:1"
add "low18d:$B7/down18/down18.hsaco:vj_hy41_down_row1_iq3xxs:18:1"
# IQ2_S dictionary gate/up
add "ctl22g:$B1/d1/gu22d.hsaco:vj_hy41_gu_row1_iq2s:22:0"
add "low22g:$B7/gu22/iq2s.hsaco:vj_hy41_gu_row1_iq2s:22:0"
"$probe" --gpu "$arms"
