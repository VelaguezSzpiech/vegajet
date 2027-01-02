#!/bin/bash
# arms.sh LANE "what this decides" "SWITCHES of base" "SWITCHES of arm 1" ["SWITCHES of arm 2" ...]   (2026-12-28)
# Several variants in one model load, 30 chats, short text; every arm twice, the second time in opposite order. Each arm names the value of EVERY switch that differs,
# NAME= turns one off. (ab.sh turns a switch off for the old arm, which is wrong for one that is on by default.) Builds nothing: run kbuild.sh and hbuild.sh LANE ab_LANE first.
L=$1; WHY=$2; shift 2; B=/srv/dev/projects/qwen4-race/lanes; D=/srv/dev/projects/qwen4-race/swarm; X=/srv/dev-bulk/builds/qwen4-swarm/lanes/$L; M=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit
[ -x $X/ab_$L ] && [ $# -ge 2 ] && [ $# -le 5 ] || { sed -n 2,4p $0; exit 2; }
rm -rf $X/k; mkdir -p $X/k; cp /srv/dev-bulk/builds/qwen4-swarm/attn/k7/*.co $X/k/
for c in $X/vj_q4_*.co; do [ -e "$c" ] || continue; cmp -s $c $X/k/${c##*/} && continue; g=${c%.co}.gate; [ -s $g ] && ! grep -q FAIL $g || { echo "$c has not passed the gate (kbuild.sh)"; exit 1; }; cp $c $X/k/; done
A="env:VJ_Q4_SHARED_ATTN=8 env:VJ_Q4_WIDE_SELECT=1 env:VJ_Q4_DENSE_ROWS=1 env:VJ_Q4_HC_ROWS=1 env:VJ_Q4_AR_PACKED=1 env:VJ_Q4_HEAD16=1"
export VJ_Q4_CACHE_PACKED=1 VJ_Q4_KV_SPLIT=1 VJ_Q4_HOST_THREADS=3 VJ_Q4_SCAN_SPLIT=47 VJ_Q4_MOE8=1 VJ_Q4_MOE_TILE=1 VJ_Q4_MOE_STRIDE=2 VJ_Q4_MOE_STREAM=1 VJ_Q4_AR_SPLIT=1 VJ_Q4_AR_STRIPE=1 VJ_Q4_VALUES_FIXED=1 VJ_Q4_SCORES_FOUR=1 VJ_Q4_INDEX_LOCAL=1 VJ_Q4_INDEX_DPP=1 VJ_Q4_VALUES_LANE=1 VJ_Q4_FULL_PIPE=1 VJ_Q4_SELECT_CUT=1 VJ_Q4_MIX_UP=1 VJ_Q4_MIX_FOUR=1 VJ_Q4_MIX_BF_ROWS=1 VJ_Q4_MIX_PLE=3 VJ_Q4_MIX_TWINS=1 VJ_Q4_MIX_DOWN_XOR=1 VJ_Q4_MIX_HEAD=1 VJ_Q4_RAW_INPUTS=1 VJ_Q4_GTT_INPUTS=1 VJ_Q4_GDN_DEFER=1 VJ_Q4_GDN_FAST=1 VJ_Q4_GTT_VERIFY=1 VJ_Q4_BACK_BATCH=1 VJ_Q4_INDEX_PLANE=1 VJ_Q4_ATTN_CO=$X/k/vj_q4_attn.co; for s in $START; do export "$s"; done
for s in "$@"; do for v in $s; do [ -n "${v#*=}" ] && export "$v"; done; done   # kernels are loaded at the start only for switches that are set then
P=$A; for s in "$@"; do for v in $s; do P="$P env:$v"; done; P="$P 30:0"; done; for ((i=$#; i>0; i--)); do for v in ${!i}; do P="$P env:$v"; done; P="$P 30:0"; done
C=($X/ab_$L --kdir $X/k --gguf $M/Qwen4-35B-A3B-UD-Q4_K_XL-ablit-00001-of-00002.gguf --ple-gguf $M/Qwen4-35B-A3B-engram-Q8_0.gguf_file)
vj check qwen4 --wait 180 -- "${C[@]}" || exit $?
[ -n "$DRY" ] && { echo "$P"; exit 0; }
n=$(date +%m%d-%H%M%S); G=$B/$L/work/arms_$n; echo "log $G.log"
$B/bin/gpuq run --exclusive --wait 7200 --max-sec 600 --stop-on-disconnect --purpose qwen4-arms-$L --desc "$WHY" -- "${C[@]}" --cache-gb 1 --secs 4 --sustain 60 --slots 30 --max-seq 8192 --ctx $D/ctx2 --templog $G.temps --plan "$P" > $G.log 2>&1; rc=$?
python3 - $G.log $rc "$@" <<'P'
import re,sys
f,rc,*A=sys.argv[1:]; t=open(f,errors='replace').read(); v=[float(x) for x in re.findall(r'^RESULT chats=30 .*?step median ([\d.]+)',t,re.M)]; n=len(A); ex=re.findall(r'^EXACT.*',t,re.M)
if len(v)!=2*n or rc!='0': print(f'FAILED rc {rc}, {len(v)} of {2*n} results'); print('\n'.join(x[:250] for x in t.splitlines()[-6:])); sys.exit(1)
b=(v[0]+v[-1])/2
for i,a in enumerate(A): m=(v[i]+v[2*n-1-i])/2; print(f'{m:6.2f} ms ({v[i]}, {v[2*n-1-i]})  {b-m:+.2f} ms saved  {a}')
print(ex[-1] if ex else 'no EXACT line')
P
exit $rc
