#!/bin/bash
# ab.sh LANE "NAME=VALUE ..." "what this decides" [short|long]: whole model, old against new twice in one load, 30 and 16 chats. Adds a line to SCORES.tsv.
# The switches are set for the new arm only. START="NAME=VALUE ..." sets startup switches for both arms. short: 2,500 tokens per chat; long: 118,000 (attention only).
L=$1; SW=$2; WHY=$3; MODE=${4:-short}; B=/srv/dev/projects/qwen4-race/lanes; D=/srv/dev/projects/qwen4-race/swarm; X=/srv/dev-bulk/builds/qwen4-swarm/lanes/$L; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
[ -d $B/$L/src ] && [ -n "$SW" ] && [ -n "$WHY" ] || { sed -n 2,3p $0; exit 2; }
$B/hbuild.sh $L ab_$L || { echo "does not compile"; exit 1; }
rm -rf $X/k; mkdir -p $X/k; cp /srv/dev-bulk/builds/qwen4-swarm/attn/k7/*.co $X/k/
for c in $X/vj_q4_*.co; do [ -e "$c" ] || continue; cmp -s $c $X/k/${c##*/} && continue; g=${c%.co}.gate; [ -s $g ] && ! grep -q FAIL $g || { echo "$c has not passed the gate (kbuild.sh)"; exit 1; }; cp $c $X/k/; done
on=; off=; for s in $SW; do on="$on env:$s"; off="$off env:${s%%=*}="; done
A="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=3 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=2 VJ_Q4_MOE_STREAM=1 VJ_Q4_AR_SPLIT=1 VJ_Q4_AR_STRIPE=1 VJ_Q4_VALUES_FIXED=1 VJ_Q4_SCORES_FOUR=1 VJ_Q4_INDEX_LOCAL=1 VJ_Q4_INDEX_DPP=1 VJ_Q4_VALUES_LANE=1 VJ_Q4_FULL_PIPE=1 VJ_Q4_SELECT_CUT=1 VJ_Q4_MIX_UP=1 VJ_Q4_MIX_FOUR=1 VJ_Q4_MIX_BF_ROWS=1 VJ_Q4_MIX_PLE=3 VJ_Q4_MIX_TWINS=1 VJ_Q4_MIX_DOWN_XOR=1 VJ_Q4_MIX_HEAD=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_GTT_INPUTS=1 VJ_Q4_GDN_DEFER=1 VJ_Q4_GDN_FAST=1 VJ_Q4_GTT_VERIFY=1 VJ_Q4_BACK_BATCH=1 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO=$X/k/vj_q4_attn.co; for s in $START; do export "$s"; done
C="--max-seq 8192 --ctx $D/ctx2"; T=420; [ $MODE = long ] && C="--max-seq 122880 --ctx $D/ctx118 --pin 1 --park /srv/ai/work/qwen4-park --park-gb 6" && T=900
n=$(date +%m%d-%H%M%S); G=$B/$L/work/ab_$n; echo "log $G.log"
# Checks shared by all engines (2026-12-28): 6 = repair the build, 75 = the queue is closed, not your fault
vj check qwen4 --wait 180 -- $X/ab_$L --kdir $X/k --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file || exit $?
$B/bin/gpuq run --exclusive --wait 7200 --max-sec $T --stop-on-disconnect --purpose qwen4-ab-$L --desc "$WHY" -- $X/ab_$L --kdir $X/k --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file --cache-gb 1 --secs 4 --sustain 60 --slots 30 $C --templog $G.temps --plan "$A 30:0 16:0$on 30:0 16:0$off 30:0 16:0$on 30:0 16:0" > $G.log 2>&1; rc=$?
python3 - "$G.log" "$L" "$SW" "$MODE" "$rc" "$(git -C $B/$L/src rev-parse --short HEAD)$(git -C $B/$L/src diff --quiet || echo +)" $B/SCORES.tsv <<'P'
import re,sys,time,os
f,l,sw,mode,rc,co,out=sys.argv[1:]; t=open(f,errors='replace').read()
v=[(int(a),float(b)) for a,b in re.findall(r'^RESULT chats=(\d+) .*?step median ([\d.]+)',t,re.M)]
ex=re.findall(r'^EXACT.*',t,re.M); ex=ex[-1] if ex else 'no EXACT line'; same=' 0 runs differ' in ex
if len(v)!=8 or rc!='0': print(f'FAILED rc {rc}, {len(v)} of 8 results. Last lines:'); print('\n'.join(x[:250] for x in t.splitlines()[-4:])); r=['-']*4
else:
    o=lambda i:(v[i][1]+v[i+4][1])/2; r=[f'{x:.2f}' for x in(o(0),o(2),o(1),o(3))]
    print(f'30 chats {r[0]} -> {r[1]} ms (single {v[0][1]} {v[4][1]} | {v[2][1]} {v[6][1]}); 16 chats {r[2]} -> {r[3]} ms; {ex}')
new=not os.path.exists(out)
with open(out,'a') as g:
    if new: g.write('time\tlane\tcommit\tmode\tswitches\told30\tnew30\told16\tnew16\tsame bits\n')
    g.write('\t'.join([time.strftime('%d %H:%M'),l,co,mode,sw,*r,'yes' if same else 'NO'])+'\n')
P
exit $rc
