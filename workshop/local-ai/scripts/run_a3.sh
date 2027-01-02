#!/usr/bin/env bash
# Triage action 3: MTP n-max 3/4/5/3 interleaved at 8K, p-min constant 0.
# Requires: guard up, cap 200 W, port 18110 free, no other GPU load.
set -u
cd $HOME/local-ai
run() { # label n
  python3 scripts/mi50-flash-test.py --mode server --mixed --label "$1" \
    --ncmoe 5 --split 42,6 --ctx 10240 --cap 200 \
    --request results/flash-20261108-8k.request.json \
    --extra "--moe-cache-mib 0 -ub 1024 --spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max $2 --spec-draft-p-min 0" \
    >"/tmp/a3-$1.log" 2>&1
  echo "== $1 rc=$? =="
  grep -E 'RUN_FAILURE|outcome' "/tmp/a3-$1.log" | tail -2
  sleep 40
}
run mtp-n3-rep 3
run mtp-n4 4
run mtp-n5 5
run mtp-n3-rep2 3
echo "== summaries =="
ls -t results/*mtp-n3-rep*.summary.json results/*mtp-n4.summary.json results/*mtp-n5.summary.json 2>/dev/null | head -6
echo "== gates =="
p() { ls -t results/*"$1".summary.json 2>/dev/null | head -1 | sed 's/\.summary\.json$//'; }
A=$(p mtp-n3-rep); B=$(p mtp-n4); C=$(p mtp-n5); D=$(p mtp-n3-rep2)
echo "-- n3 vs n4"; python3 scripts/ab_compare.py "$A" "$B" 2>&1 | tail -6 || true
echo "-- n3 vs n5"; python3 scripts/ab_compare.py "$A" "$C" 2>&1 | tail -6 || true
echo "-- n3 vs n3-rep2 (noise check)"; python3 scripts/ab_compare.py "$A" "$D" 2>&1 | tail -6 || true
