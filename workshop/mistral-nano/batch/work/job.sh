#!/bin/bash
# job.sh MODEL(small|real) TOPK NAME:ARGS.. : engine runs one after the other inside one GPU job; the first failure ends the job with its code
set -u; cd /srv/dev-bulk/builds/m5n/batch/work; model=$1 topk=$2; shift 2
if [ $model = small ]; then a="--gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --prompts lanes.jsonl"
else a="--gguf $(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf) --prompts real_lanes.jsonl"; fi
for r in "$@"; do timeout 270 ./t5/vj_m5n_engine $a --devices 0,1,2 --chunk 32 --dsa-topk $topk ${r#*:} > ${r%%:*}.log 2>&1 || { rc=$?; echo "${r%%:*}: rc=$rc"; tail -2 ${r%%:*}.log; exit $rc; }; done
