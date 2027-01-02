D=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4; S=$(ls $D/*.gguf 2>/dev/null || ls /srv/ai/work/mistral5-nano-gguf/*.gguf); W=/srv/dev-bulk/builds/m5n/wins/work; V=$1; shift
timeout 560 $W/$V/vj_m5n_engine --gguf $S --devices 0,1,2 --prompts $W/real.jsonl "$@" > $W/real_$V.log 2>&1
