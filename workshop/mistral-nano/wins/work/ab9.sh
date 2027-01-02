B=/srv/dev-bulk/builds/m5n; W=$B/wins/work; E="--gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2"
r() { n=$1; v=$2; shift 2; timeout 30 $W/$v/vj_m5n_engine $E --prompts $W/m3.jsonl "$@" > $W/ab9_$n.log 2>&1; }
r a v9; r old v8; r b v9; r sys v9 --ar-system
timeout 30 $W/v9/vj_m5n_engine $E --prompts $W/short.jsonl --profile > $W/prof9.log 2>&1
timeout 30 $W/v9/vj_m5n_engine $E --ids $(cat $B/mtp-prefill/work/ids.txt) -n 1 --dump $W/got_v9 > $W/dump9.log 2>&1
