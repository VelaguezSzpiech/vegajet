#!/bin/sh
# Real-weight parity of blocks 0..N-1 on card 1:  tools/m5n/parity_real.sh WORKDIR [N=6] [MODEL.gguf]
# Runs the CPU oracle (int8 emulation), then one short gpuq job, then compares per block.
set -eu
src=$(cd "$(dirname "$0")/../.." && pwd)
w=${1:?usage: parity_real.sh WORKDIR [N] [MODEL.gguf]}
n=${2:-6}
d=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4
m=${3:-$(ls "$d"/*.gguf 2>/dev/null | head -1)}
[ -n "$m" ] && [ -f "$m" ] || { echo "no verified model in $d"; exit 1; }
[ ! -e "$m.aria2" ] || { echo "$m is still downloading"; exit 1; }
ids=$(cd "$src/tools/m5n" && python3 -c 'from m5n_tok import Tekken
t = Tekken("/srv/dev-bulk/builds/m5n/engine/work/tekken.json")
print(",".join(map(str, t.encode_chat("What is the capital of France?"))))')
"$src/tools/m5n/build_engine.sh" "$w/build"
rm -rf "$w/ref" "$w/got"
python3 "$src/tools/m5n/m5n_oracle.py" run --ckpt "$m" --tokens "$ids" -n 4 --layers "$n" --int8-act --cache-gb 16 --dump "$w/ref"
/usr/local/bin/gpuq run --cards 1 --wait 600 --max-sec 120 --stop-on-disconnect --purpose m5n-engine -- \
    "$w/build/vj_m5n_engine" --gguf "$m" --ids "$ids" -n 4 --layers "$n" --dump "$w/got"
python3 "$src/tools/m5n/m5n_oracle.py" cmp --ref "$w/ref" --got "$w/got" --min-cos 0.998 -v
