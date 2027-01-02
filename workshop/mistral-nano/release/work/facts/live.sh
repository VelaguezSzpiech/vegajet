set -eu
gpuq explain --cards 0,1,2
gpuq run --cards 0,1,2 --power-cap 175 --max-sec 299 --wait 30 --purpose nano-facts --desc "Measure stacked raw and one-draft timing and exact Pi token counts in one diagnostic load." -- bash test.sh "$1.jsonl" fast > "$1.log" 2>&1
