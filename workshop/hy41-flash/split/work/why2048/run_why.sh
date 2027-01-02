#!/bin/bash
# run_why.sh NAME   ONLY THE COORDINATOR starts this through card.sh (lane split).
# Reads split/work/long/prompts/p2112.i32 with the release prefill engine (way rows128all) and requires next token 50459
# (the one-row release decode reference in run_tail_ref.sh).
set -uo pipefail
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split/why_eng; S=/srv/dev-bulk/builds/hy41/split/long
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S; P=$R/split/work/long/prompts
OUT=$O/run_why; rm -rf "$OUT"; mkdir -p "$OUT"
n=${1:-}
[ -n "$n" ] || { sed -n 2,5p "$0"; exit 2; }
(cd "$O/mod" && awk '{print $1"  "$NF}' SHA256SUMS | timeout 60 sha256sum -c --quiet) || { echo "mod SHA256SUMS FAIL"; exit 3; }
(cd "$O" && sha256sum -c --quiet SHA256SUMS.engine) || { echo "engine SHA256SUMS FAIL"; exit 3; }
m=$(curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))') || { echo "temperature not readable"; exit 4; }
echo "start: hottest memory $m C, commit $(git -C "$S" rev-parse --short HEAD)"
[ "$m" -le 50 ] || { echo "memory at $m C, start at 50 or less"; exit 4; }
export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 PYTHONDONTWRITEBYTECODE=1
"$R/memguard.sh" 20 "$O/hy41_prefill_engine" --model "$M-00001-of-00002.gguf" --table "$M-00002-of-00002.gguf" --mod "$O/mod" \
  --context 2144 --batch 64 --allow-large-batch --case "p2112:$P/p2112.i32" > "$OUT/card.log" 2>&1
r=$?
echo "engine rc=$r"
grep -E '^(READ|NEXT|FATAL)' "$OUT/card.log" | cut -c1-300
[ "$r" = 0 ] || { echo "WHY CHECK FAIL: engine rc=$r"; exit 1; }
python3 -I - "$OUT/card.log" <<'PY' || { echo "WHY CHECK FAIL"; exit 1; }
import re,sys
s=open(sys.argv[1]).read()
if 'FATAL' in s or 'DIFFER' in s: print('bad log line'); sys.exit(1)
m=re.search(r'^READ p2112: .*next token (\d+)',s,re.M)
if not m: print('no READ line'); sys.exit(1)
tok=int(m.group(1)); print('next token',tok,'wanted 50459')
sys.exit(0 if tok==50459 else 1)
PY
echo "WHY CHECK PASS"
exit 0
