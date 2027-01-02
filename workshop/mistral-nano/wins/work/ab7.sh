B=/srv/dev-bulk/builds/m5n; W=$B/wins/work; E="--gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2"
r() { n=$1; shift; timeout 30 $W/v7/vj_m5n_engine $E --prompts $W/m3.jsonl "$@" > $W/ab7_$n.log 2>&1; }
r a; r un --no-merge; r b; r unsys --no-merge --ar-system
timeout 30 $W/v7/vj_m5n_engine $E --prompts $W/short.jsonl --profile > $W/prof7.log 2>&1
timeout 30 $W/v7/vj_m5n_engine $E --ids $(cat $B/mtp-prefill/work/ids.txt) -n 1 --dump $W/got_v7 > $W/dump7.log 2>&1
