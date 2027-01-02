set -eu
gpuq explain --cards 0,1,2
gpuq run --cards 0,1,2 --power-cap 175 --max-sec 299 --wait 30 --purpose nano-wave-pi --desc "Verify the selected dense kernels on exact cached traces and measure eight and ten simultaneous Pi sessions." -- bash test.sh "$1.jsonl" fast > "$1.log" 2>&1
