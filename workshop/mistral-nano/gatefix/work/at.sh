cd /srv/dev-bulk/builds/m5n/gatefix/work
for n in attn attn_down; do echo $n; done | xargs -P3 -I{} ./cc.sh ../src vj_m5n_{} x/{}; ./g1f.sh x/attn_down.co x/attn.co 
for k in "attn_down attn_down" "attn attn_chunk" ; do set -- $k; ./stat.py base/vj_m5n_$1.s x/$1.s vj_m5n_$2 | tail -2; done
for n in attn_down attn; do echo $n; done | xargs -P3 -I{} ./cc.sh ../src vj_m5n_{} x/{}d -gline-tables-only
for k in "attn attn_chunk"; do set -- $k;echo $2; python3 live.py x/$1d.co vj_m5n_$2 5 | awk '{$1=$1};1' | cut -c1-120;done
