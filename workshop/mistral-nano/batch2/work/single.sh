#!/bin/bash
# single.sh small|real [BUILD]: one chat, all settings of single.py in one load; run through gq.sh, then: single.py check single_$1.log
set -u; W=/srv/dev-bulk/builds/m5n; cd $W/batch2/work
if [ $1 = small ]; then a="--gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6"; else a="--gguf $(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)"; fi
timeout 280 ./${2:-t13}/vj_m5n_engine $a --devices 0,1,2 --chunk 32 --shortlist 262144 --prompts single_$1.jsonl > single_$1.log 2> single_$1.err
