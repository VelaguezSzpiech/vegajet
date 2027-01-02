B=/srv/dev-bulk/builds/m5n; W=$B/wins/work; E="--gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2"
r() { n=$1; shift; timeout 30 $W/v6/vj_m5n_engine $E --prompts $W/m3.jsonl "$@" > $W/ab6_$n.log 2>&1; }
r a; r all --fence-all; r sys --ar-system; r allsys --ar-system --fence-all; r b
timeout 30 $W/v6/vj_m5n_engine $E --prompts $W/short.jsonl --profile > $W/prof6.log 2>&1
timeout 30 $W/v6/vj_m5n_engine $E --ids $(cat $B/mtp-prefill/work/ids.txt) -n 1 --dump $W/got_v6 > $W/dump6.log 2>&1
