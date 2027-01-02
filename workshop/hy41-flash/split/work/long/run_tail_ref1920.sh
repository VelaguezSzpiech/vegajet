#!/bin/bash
# run_tail_ref.sh NAME TAILLOG   coordinator only, lane split: the one-row decode reference alone (too slow to share a lease), then the verdict against TAILLOG.
set -uo pipefail
O=/srv/dev-bulk/builds/hy41/split/long_eng; R=/srv/dev/projects/hy41-flash; W=$R/split/work/long
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; OUT=$O/run_tail_ref1920; rm -rf "$OUT"; mkdir -p "$OUT"; T=${2:?}
(cd "$O/mod" && awk '{print $1"  "$NF}' SHA256SUMS | timeout 60 sha256sum -c --quiet) || exit 3
(cd "$O" && sha256sum -c --quiet SHA256SUMS.engine) || exit 3
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 PYTHONDONTWRITEBYTECODE=1
"$R/memguard.sh" 20 "$O/hy41_engine" --model "$M-00001-of-00002.gguf" --table "$M-00002-of-00002.gguf" --mod "$O/mod" --context 2144 --case "prompt:$W/prompts/p1920.i32:16:" > "$OUT/ref.log" 2>&1
r=$?; echo "reference rc=$r"; grep -E '^(case prompt|FATAL|MEASURED)' "$OUT/ref.log" | cut -c1-300
v=0; python3 -I -c "import re,sys; a=re.search(r\"^NEXT 16 TOKENS prompt: (.*)$\",open(sys.argv[1]).read(),re.M)[1].split(); b=re.search(r\"^case prompt: \d+ tokens in, out: (.*)$\",open(sys.argv[2]).read(),re.M)[1].split(); n=sum(x==y for x,y in zip(a,b)); print(\"equal\",n,\"of 16\",a,b); sys.exit(0 if a==b else 1)" "$T" "$OUT/ref.log" || v=$?
[ $r = 0 ] && [ $v = 0 ] && echo "TAIL CHECK PASS" || { echo "TAIL CHECK FAIL"; exit 1; }
