#!/bin/sh
cd /srv/dev-bulk/builds/m5n/gatefix/work
for n in overlap attn_down multi moe; do echo $n; done | xargs -P3 -I{} ./cc.sh ../src vj_m5n_{} x/{}; ./g1f.sh x/overlap.co x/attn_down.co x/multi.co x/moe.co | grep -E "down|_lat|stage2|set_m|moe_up"
for k in "overlap down_mix" "attn_down attn_down" "moe moe_down" "multi stage2_m"; do set -- $k; ./stat.py base/vj_m5n_$1.s x/$1.s vj_m5n_$2 | tail -2; done
for n in overlap attn_down moe multi; do echo $n; done | xargs -P3 -I{} ./cc.sh ../src vj_m5n_{} x/{}d -gline-tables-only
for k in "overlap down_mix" "attn_down attn_down" "moe moe_down" "multi stage2_m"; do set -- $k;echo $2; python3 live.py x/$1d.co vj_m5n_$2 5 | grep pressure|cut -c1-120;done
