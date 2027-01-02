#!/bin/bash
# run_long2048.sh NAME   ONLY THE COORDINATOR starts this through card.sh (lane split).
# One card load: full batched prefill of a 2112-token prompt (passes 2048 with the long kernels, 16 decode_after steps)
# and of a 4096-token prompt (16 batches past 2048). PASS = exit 0, p2112 tokens equal the recorded tail mode result, speed rules met.
set -uo pipefail
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split/long2048_eng; S=/srv/dev-bulk/builds/hy41/split/long
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; P=$R/split/work/long/prompts; W=$R/split/work/long2048
OUT=$O/run_long2048; rm -rf "$OUT"; mkdir -p "$OUT"
n=${1:-}
[ -n "$n" ] || { sed -n 2,4p "$0"; exit 2; }
(cd "$O/mod" && awk '{print $1"  "$NF}' SHA256SUMS | timeout 60 sha256sum -c --quiet) || { echo "mod SHA256SUMS FAIL"; exit 3; }
(cd "$O" && sha256sum -c --quiet SHA256SUMS.engine) || { echo "engine SHA256SUMS FAIL"; exit 3; }
m=$(curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))') || { echo "temperature not readable"; exit 4; }
echo "start: hottest memory $m C, commit $(git -C "$S" rev-parse --short HEAD)"
[ "$m" -le 50 ] || { echo "memory at $m C, start at 50 or less"; exit 4; }
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 PYTHONDONTWRITEBYTECODE=1
COMMON=(--model "$M-00001-of-00002.gguf" --table "$M-00002-of-00002.gguf" --mod "$O/mod")
"$R/memguard.sh" 20 "$O/hy41_prefill_engine" "${COMMON[@]}" --context 4128 --batch 64 --allow-large-batch --decode-after 16 \
    --case "p2112:$P/p2112.i32" --case "p4096:$P/p4096.i32" > "$OUT/card.log" 2>&1
r=$?
echo "engine rc=$r"
grep -E '^(READ|NEXT|FATAL)' "$OUT/card.log" | cut -c1-300
grep -E '^case p(2112|4096) chunk (16|31) ' "$OUT/card.log" | cut -c1-200
[ "$r" = 0 ] || { echo "LONG CHECK FAIL: engine rc=$r"; exit 1; }
python3 -I "$W/long_verdict.py" "$OUT/card.log" || { echo "LONG CHECK FAIL"; exit 1; }
echo "LONG CHECK PASS"
exit 0
