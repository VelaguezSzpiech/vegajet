set -eu
gpuq explain --cards 0,1,2
gpuq run --cards 0,1,2 --power-cap 175 --max-sec 40 --wait 30 --purpose nano-cell-test --desc "Isolate pair40 exchange and mixer parity with fixed FP16 inputs without loading the model." -- bash mini.sh >"$1.log" 2>&1
