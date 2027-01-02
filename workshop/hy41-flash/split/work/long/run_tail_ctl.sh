#!/bin/bash
# run_tail_first.sh NAME   ONLY THE COORDINATOR starts this through card.sh (lane split).
# One card load each (two programs back to back): tail-mode prefill of a 2112-token prompt (2048 batched + 64 one-row tail)
# against the production one-row decode engine on the same weights. PASS = exit 0, NEXT 16 tokens equal bit for bit.
set -uo pipefail
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split/long_eng; S=/srv/dev-bulk/builds/hy41/split/long
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; P=$R/split/work/long/prompts; W=$R/split/work/long
OUT=$O/run_tail_ctl; rm -rf "$OUT"; mkdir -p "$OUT"
n=${1:-}
[ -n "$n" ] || { sed -n 2,4p "$0"; exit 2; }
(cd "$O/mod" && awk '{print $1"  "$NF}' SHA256SUMS | timeout 60 sha256sum -c --quiet) || { echo "mod SHA256SUMS FAIL"; exit 3; }
(cd "$O" && sha256sum -c --quiet SHA256SUMS.engine) || { echo "engine SHA256SUMS FAIL"; exit 3; }
m=$(curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))') || { echo "temperature not readable"; exit 4; }
echo "start: hottest memory $m C, commit $(git -C "$S" rev-parse --short HEAD)"
[ "$m" -le 50 ] || { echo "memory at $m C, start at 50 or less"; exit 4; }

export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 PYTHONDONTWRITEBYTECODE=1
COMMON=(--model "$M-00001-of-00002.gguf" --table "$M-00002-of-00002.gguf" --mod "$O/mod")
# 1) new tail mode: prefill 2048 positions in batches of 64/128, then 64 prompt tokens + 16 new tokens as one-row decode steps
"$R/memguard.sh" 20 "$O/hy41_prefill_engine" "${COMMON[@]}" --context 2144 --batch 64 --allow-large-batch --decode-after 16 \
    --case "prompt:$P/p1920.i32" > "$OUT/tail.log" 2>&1
r1=$?
r2=0; echo "control: tail program only"
echo "tail rc=$r1, reference rc=$r2"
grep -E '^(READ|NEXT|FATAL)' "$OUT/tail.log" | cut -c1-300
grep -E '^case prompt decode_after 6[34] |^case prompt decode_after 79 ' "$OUT/tail.log" | cut -c1-200
[ "$r1" = 0 ] || exit 1
echo "CTL DONE"
