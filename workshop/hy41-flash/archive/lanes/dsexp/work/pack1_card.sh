#!/bin/bash
# pack1_card.sh: one card load, packed small-expert arms (AHEAD=1 and AHEAD=2) plus IQ2_S dictionary.
set -eu
B1=/srv/dev-bulk/builds/hy41/dsexp/pack1/hs
B2=/srv/dev-bulk/builds/hy41/dsexp/pack2/hs
BASE=/srv/dev-bulk/builds/hy41/dsexp/pack1/base/vj_kfd_base.hsaco
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 HY41_BASE=$BASE
arms="c1:$B1/c1/gu22.hsaco:vj_hy41_gu_row1_iq2s:22:0"
arms="$arms,d1:$B1/d1/gu22d.hsaco:vj_hy41_gu_row1_iq2s:22:0"
arms="$arms,ro1:$B1/ro1/gu22ro.hsaco:vj_hy41_gu_row1_iq2s:22:0"
arms="$arms,rod1:$B1/dro1/gu22dro.hsaco:vj_hy41_gu_row1_iq2s:22:0"
arms="$arms,a2c1:$B2/a2_gu22/gu22.hsaco:vj_hy41_gu_row1_iq2s:22:0"
arms="$arms,a2d1:$B2/a2_gu22d/gu22d.hsaco:vj_hy41_gu_row1_iq2s:22:0"
arms="$arms,c1:$B1/c1/gu16.hsaco:vj_hy41_gu_row1_iq2xxs:16:0"
arms="$arms,a2c1:$B2/a2_gu16/gu16.hsaco:vj_hy41_gu_row1_iq2xxs:16:0"
arms="$arms,c1:$B1/c1/gu18.hsaco:vj_hy41_gu_row1_iq3xxs:18:0"
arms="$arms,a2c1:$B2/a2_gu18/gu18.hsaco:vj_hy41_gu_row1_iq3xxs:18:0"
arms="$arms,c1:$B1/c1/down18.hsaco:vj_hy41_down_row1_iq3xxs:18:1"
arms="$arms,a2c1:$B2/a2_down18/down18.hsaco:vj_hy41_down_row1_iq3xxs:18:1"
/srv/dev-bulk/builds/hy41/dsexp/pack1/bin/hy41_exp_probe --gpu "$arms"
