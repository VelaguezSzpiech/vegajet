set -eu
gpuq explain --cards 0,1,2
gpuq run --cards 0,1,2 --power-cap 175 --max-sec 299 --wait 30 --purpose nano-reg1 --desc "Check direct Q8 projections, wide drafts, token parity and recall in a single Nano load." -- bash test.sh "$1.jsonl" fast > "$1.log" 2>&1
