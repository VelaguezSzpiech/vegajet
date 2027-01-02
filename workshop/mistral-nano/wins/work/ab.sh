#!/bin/sh
# old vs new raw decode on one card, alternating order; synthetic 6-block model, so only the ratio means anything
B=/srv/dev-bulk/builds/m5n; M=$B/mtp-prefill/work/synth6m.gguf; P=$B/wins/work/p64.jsonl
run() { n=$1; d=$2; shift 2; $d/vj_m5n_engine --gguf $M --layers 6 --prompts $P "$@" 2>&1 | grep -E "VJ_M5N|out|die|error|engine:" |
  python3 -c "import sys,json
for l in sys.stdin:
    if 'VJ_M5N' in l:
        j=json.loads(l[l.index('{'):]); print('$n', 'ms/token %.3f'%(j['decode_ms']/(len(j['ids'])-1)), hash(tuple(j['ids']))%100000, j['ids'][:6])
    else: print('$n', l.strip())"; }
export PYTHONHASHSEED=0
for r in 1 2; do
  run base $B/wins/work/base; run wins $B/wins/work/wins; run wins-hostka $B/wins/work/wins --host-kernarg
  run wins-noahead $B/wins/work/wins --no-ahead; run wins $B/wins/work/wins; run base $B/wins/work/base
done
