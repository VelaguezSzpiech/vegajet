set -eu
test -x ./vj_m5n_engine_ar
gpuq explain --cards 0,1,2
gpuq run --cards 0,1,2 --power-cap 175 --max-sec 299 --wait 30 --purpose nano-bar0-pi --desc "Compare paired BAR0 packets against stock and recheck cached Pi throughput with ten resident contexts." -- bash test.sh "$1.jsonl" fast > "$1.log" 2>&1
