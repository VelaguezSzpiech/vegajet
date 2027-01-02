W=/srv/dev-bulk/builds/m5n/wins/work; V=$1; G=$(ls /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
sh $W/real2.sh $V
timeout 200 $W/$V/vj_m5n_engine --gguf $G --devices 0,1,2 --prompts $W/short.jsonl --profile > $W/realprof_$V.log 2>&1
timeout 200 $W/$V/vj_m5n_engine --gguf $G --devices 0,1,2 --chunk 1 --ids $(cat $W/par40/ids.txt) -n 4 --dump $W/real40_$V > $W/real40_$V.log 2>&1
