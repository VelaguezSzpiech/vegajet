# one-token path (chunk 1) against the CPU references: 6 blocks for builds $@, then all 40 real blocks with speed for the last one
B=/srv/dev-bulk/builds/m5n; W=$B/wins/work; for v in "$@"; do
timeout 40 $W/$v/vj_m5n_engine --gguf $B/mtp-prefill/work/synth6m.gguf --layers 6 --devices 0,1,2 --chunk 1 --ids $(cat $B/mtp-prefill/work/ids.txt) -n 1 --dump $W/one_$v > $W/one_$v.log 2>&1; done
