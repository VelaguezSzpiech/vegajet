#!/usr/bin/env bash
# Triage action 4: ngram-mod stacked on MTP on the edit fixture. Compare TURN 1 only.
set -u
cd $HOME/local-ai
base=(--mode server --mixed --ncmoe 5 --split 42,6 --ctx 10240 --cap 200
      --request results/edit8k.request.json)
python3 scripts/mi50-flash-test.py "${base[@]}" --label edit-mtp3 \
  --extra "--moe-cache-mib 0 -ub 1024 --spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3" \
  >/tmp/a4-edit-mtp3.log 2>&1; echo "edit-mtp3 rc=$?"
sleep 40
python3 scripts/mi50-flash-test.py "${base[@]}" --label edit-mtp3-ngram \
  --extra "--moe-cache-mib 0 -ub 1024 --spec-type draft-mtp,ngram-mod --spec-ngram-mod-n-max 4 -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3" \
  >/tmp/a4-edit-mtp3-ngram.log 2>&1; echo "edit-mtp3-ngram rc=$?"
for arm in edit-mtp3 edit-mtp3-ngram; do
  f=$(ls -t results/*"$arm".summary.json | head -1); echo "== $arm $f"; python3 - "$f" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print({k:d.get(k) for k in ('outcome','turns_completed')}, d.get('peaks'))
PY
  grep -E 'accepted|accept' results/$(basename "${f%.summary.json}").log | tail -3
done
echo "== gate (turn-1 decode, bar 10%) =="
python3 scripts/ab_compare.py "$(ls -t results/*edit-mtp3.summary.json|head -1|sed 's/\.summary\.json$//')" "$(ls -t results/*edit-mtp3-ngram.summary.json|head -1|sed 's/\.summary\.json$//')" --bar 10 | tail -6
