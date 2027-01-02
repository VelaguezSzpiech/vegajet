#!/bin/bash
# pre.sh small|real [BUILD]: prompts with every order of launches in one load; then: pre.py check pre_$1.log
set -u; W=/srv/dev-bulk/builds/m5n/release/work/audit12; cd $W/batch2/work
if [ $1 = small ]; then a="--gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6"; else a="--gguf $(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)"; fi
mkdir -p pre_fin; rm -f pre_fin/*.f32  # the engine writes only new files
timeout 280 ./${2:-t17}/vj_m5n_engine $a --devices 0,1,2 --chunk 32 --shortlist 262144 --prompts pre.jsonl > pre_$1.log 2> pre_$1.err
