B=/srv/dev-bulk/builds/m5n; W=$B/wins/work; E="--gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2"
r() { n=$1; v=$2; shift 2; timeout 30 $W/$v/vj_m5n_engine $E --prompts $W/m3.jsonl "$@" > $W/ab8_$n.log 2>&1; }
r a v8; r old v7; r b v8; r un v8 --no-merge
timeout 30 $W/v8/vj_m5n_engine $E --prompts $W/short.jsonl --profile > $W/prof8.log 2>&1
timeout 30 $W/v8/vj_m5n_engine $E --ids $(cat $B/mtp-prefill/work/ids.txt) -n 1 --dump $W/got_v8 > $W/dump8.log 2>&1
