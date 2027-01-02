S=/srv/ai/work/mistral5-nano-gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf; D=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4
W=/srv/dev-bulk/builds/m5n/wins/work; [ -e $S ] || S=$(ls $D/*.gguf)
timeout 560 $W/wins/vj_m5n_engine --gguf $S --devices 0,1,2 --prompts $W/real.jsonl "$@" > $W/real.log 2>&1
