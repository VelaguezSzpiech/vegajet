#!/bin/bash
# tab_card.sh: controls vs VJ_HY_TAB_GLOBAL for all 8 packed expert shapes in one process.
set -eu
B1=/srv/dev-bulk/builds/hy41/dsexp/pack1/hs
B4=/srv/dev-bulk/builds/hy41/dsexp/pack4/hs
BASE=/srv/dev-bulk/builds/hy41/dsexp/pack1/base/vj_kfd_base.hsaco
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 HY41_BASE=$BASE
probe=/srv/dev-bulk/builds/hy41/dsexp/pack1/bin/hy41_exp_probe
arms=""
add() { [ -z "$arms" ] || arms="$arms,"; arms="$arms$1"; }
# IQ4_XS gate/up and down (fmt 23)
add "ctl23g:$B4/ctlg23/iq4xs.hsaco:vj_hy41_gu_row1_iq4xs:23:0"
add "tab23g:$B4/gu23/iq4xs.hsaco:vj_hy41_gu_row1_iq4xs:23:0"
add "ctl23d:$B4/ctld23/down23.hsaco:vj_hy41_down_row1_iq4xs:23:1"
add "tab23d:$B4/down23/down23.hsaco:vj_hy41_down_row1_iq4xs:23:1"
# IQ3_S gate/up and down (fmt 21)
add "ctl21g:$B4/ctlg21/iq3s.hsaco:vj_hy41_gu_row1_iq3s:21:0"
add "tab21g:$B4/gu21v64/iq3s_tabg.hsaco:vj_hy41_gu_row1_iq3s_tabg:21:0"
add "ctl21d:$B4/ctld21/down21.hsaco:vj_hy41_down_row1_iq3s:21:1"
add "tab21d:$B4/down21v64/down21.hsaco:vj_hy41_down_row1_iq3s_tabg:21:1"
# IQ3_XXS gate/up and down (fmt 18)
add "ctl18g:$B1/c1/gu18.hsaco:vj_hy41_gu_row1_iq3xxs:18:0"
add "tab18g:$B4/gu18/iq3xxs.hsaco:vj_hy41_gu_row1_iq3xxs:18:0"
add "ctl18d:$B1/c1/down18.hsaco:vj_hy41_down_row1_iq3xxs:18:1"
add "tab18d:$B4/down18v64/down18.hsaco:vj_hy41_down_row1_iq3xxs:18:1"
# IQ2_XXS gate/up (fmt 16)
add "ctl16g:$B1/c1/gu16.hsaco:vj_hy41_gu_row1_iq2xxs:16:0"
add "tab16g:$B4/gu16/iq2xxs.hsaco:vj_hy41_gu_row1_iq2xxs:16:0"
# IQ2_S dictionary gate/up (fmt 22)
add "ctl22g:$B1/d1/gu22d.hsaco:vj_hy41_gu_row1_iq2s:22:0"
add "tab22g:$B4/gu22v64/iq2s.hsaco:vj_hy41_gu_row1_iq2s:22:0"
"$probe" --gpu "$arms"
