#!/bin/bash
# many settings per load of the weights (build t7a = 096ec44); stops at the first failed job, hold or check
set -u; W=/srv/dev-bulk/builds/m5n; cd $W/batch2/work; L=$W/batch/work; C="python3 ../src/tests/m5n_fast_emu/lane_requests.py"
stop() { echo "STOPPED: $1"; exit 1; }
managed() { gpuq status | grep -q '"mode": "managed"'; }
S="--gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --prompts $L/lanes.jsonl"
R="--gguf $(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf) --prompts $L/real_lanes.jsonl"
go() { # NAME RAWLOG TOPK MODELARGS VARIANTS
  managed || stop "gpuq not managed before $1"; rm -rf $1; mkdir $1
  sh $W/wins/work/gq.sh m5n-$1 295 timeout 285 ./t7a/vj_m5n_engine $4 --devices 0,1,2 --chunk 32 --dsa-topk $3 --lanes 4 --variants "$5" --variant-dir $1 > $1.out 2>&1
  tail -1 $1.out | cut -c1-200; managed || stop "gpuq not managed after $1"; bad=0
  for f in $1/*.log; do n=$(basename $f .log); [ -s $f ] || { echo "$n: no result"; bad=1; continue; }
    $C check $L/$2.log $f > $1/$n.check || { bad=1; grep FAIL $1/$n.check | head -3; }
    grep VJ_M5N_LANES $f | python3 -c "
import sys,json
d=json.loads(sys.stdin.read().split(' ',1)[1]); print('%-14s %6.1f tok/s, median ms %s, accepted %d/%d, peak %.0f C'%('$n',d['tok_s'],d['median_ms_by_rows'],d['accepted'],d['drafted'],d['peak_junction_c']))"; tail -1 $1/$n.check; done
  [ $bad = 0 ] && grep -q '^rc=0 ' $1.out || stop $1; }
U=up-wide,router-quick
for k in 2048 64; do go v_small$k l_raw_$k $k "$S" "base=|upr=$U|push=push|all=$U,push|rg1=;1,1,1,2|rg4=;4,4,4,2|k1=$U,push;;mtp;1|k3=$U,push;;mtp;3"; done
go v_real_raw r_1 2048 "$R" "base=|upr=$U|all=$U,push|rg1=$U;1,1,1,2|rg4=$U;4,4,4,2|h1=$U;2,2,2,1|h4=$U;2,2,2,4"
go v_real_mtp r_1 2048 "$R" "k1=$U;;mtp;1|k2=$U;;mtp;2|k3=$U;;mtp;3|k1p=$U,push;;mtp;1"
echo "ALL PASSED"
