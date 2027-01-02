B=/srv/dev-bulk/builds/m5n; W=$B/wins/work; E="--gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2"
r() { n=$1; d=$2; shift 2; timeout 40 $W/$d/vj_m5n_engine $E --prompts $W/m3.jsonl "$@" > $W/ab3_$n.log 2>&1; }
r v1a v1; r v3a v4; r v2a v2; r v3sys v4 --ar-system; r v3b v4
timeout 40 $W/v4/vj_m5n_engine $E --ids $(cat $B/mtp-prefill/work/ids.txt) -n 1 --dump $W/got_v3 > $W/dump3.log 2>&1
