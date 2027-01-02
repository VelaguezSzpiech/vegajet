#!/bin/bash
# var7.sh MODEL(small|real) TOPK LANES DIR VARIANTS [ENGINE ARGS..]: build $BUILD (t10) with --variants inside one GPU job; logs in DIR/NAME.log
set -u; B=/srv/dev-bulk/builds/m5n; cd $B/batch2/work; model=$1 topk=$2 lanes=$3 dir=$4 vars=$5; shift 5; mkdir -p $dir
if [ $model = small ]; then a="--gguf /srv/ai/work/m5n-scratch/synth6b.gguf --layers 6 --prompts $B/batch/work/lanes.jsonl"
else a="--gguf $(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf) --prompts $B/batch/work/real_lanes.jsonl"; fi
timeout 280 ./${BUILD:-t10}/vj_m5n_engine $a --devices 0,1,2 --chunk 32 --dsa-topk $topk --lanes $lanes --variants "$vars" --variant-dir $dir "$@" > $dir/run.txt 2> $dir/err.txt; rc=$?
[ $rc = 0 ] || { echo "rc=$rc"; tail -3 $dir/err.txt; }
exit $rc
