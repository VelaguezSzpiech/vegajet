#!/bin/bash
# run_tail_first.sh NAME   ONLY THE COORDINATOR starts this through card.sh (lane split).
# One card load each (two programs back to back): tail-mode prefill of a 2112-token prompt (2048 batched + 64 one-row tail)
# against the production one-row decode engine on the same weights. PASS = exit 0, NEXT 16 tokens equal bit for bit.
set -uo pipefail
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split/long_eng; S=/srv/dev-bulk/builds/hy41/split/long
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; P=$R/split/work/long/prompts; W=$R/split/work/long
OUT=$O/run_tail_first; rm -rf "$OUT"; mkdir -p "$OUT"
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
    --case "prompt:$P/p2112.i32" > "$OUT/tail.log" 2>&1
r1=$?
# wait until the first program's VRAM is free again (read only), else the reference cannot start
for i in $(seq 60); do u=0; for b in 0c 45 48; do read -r v < /sys/bus/pci/devices/0000:$b:00.0/mem_info_vram_used; [ $v -gt $u ] && u=$v; done; [ $u -lt 1073741824 ] && break; sleep 0.5; done
echo "VRAM used before the reference: $((u/1048576)) MiB after $i half seconds"
# 2) reference: the production one-row decode engine reads all 2112 prompt tokens one by one on the same weights, then 16 tokens
"$R/memguard.sh" 20 "$O/hy41_engine" "${COMMON[@]}" --context 2144 --case "prompt:$P/p2112.i32:16:" > "$OUT/ref.log" 2>&1
r2=$?
echo "tail rc=$r1, reference rc=$r2"
grep -E '^(READ|NEXT|FATAL)' "$OUT/tail.log" | cut -c1-300
grep -E '^(case prompt|FATAL)' "$OUT/ref.log" | cut -c1-300
grep -E '^case prompt decode_after 6[34] |^case prompt decode_after 79 ' "$OUT/tail.log" | cut -c1-200
v=0
python3 -I "$W/tail_verdict.py" "$OUT/tail.log" "$OUT/ref.log" || v=$?
[ "$r1" = 0 ] && [ "$r2" = 0 ] || { echo "TAIL CHECK FAIL: rc tail=$r1 ref=$r2"; exit 1; }
[ "$v" = 0 ] || exit "$v"
echo "TAIL CHECK PASS"
exit 0
