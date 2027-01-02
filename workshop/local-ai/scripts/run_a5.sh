#!/usr/bin/env bash
# Triage action 5: --spec-draft-n-ubatch 128 VRAM reclaim, then spend it on --moe-cache-mib 512.
# Winner config = 68K lean: ncmoe 6, cache 0, q8_0 KV, ub 1024, MTP n3.
set -u
cd $HOME/local-ai
common=(--mode server --mixed --ncmoe 6 --split 42,6 --ctx 73728 --cap 200
        --request results/flash-20261108-68k.request.json)
mtp="--spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3"
python3 scripts/mi50-flash-test.py "${common[@]}" --label mtp-n3-68k-dub128 \
  --extra "--moe-cache-mib 0 -ub 1024 -ctk q8_0 -ctv q8_0 $mtp --spec-draft-n-ubatch 128 -lv 5" \
  >/tmp/a5-dub128.log 2>&1; echo "dub128 rc=$?"
sleep 40
python3 scripts/mi50-flash-test.py "${common[@]}" --label mtp-n3-68k-dub128-c512 \
  --extra "--moe-cache-mib 512 -ub 1024 -ctk q8_0 -ctv q8_0 $mtp --spec-draft-n-ubatch 128 -lv 5" \
  >/tmp/a5-dub128-c512.log 2>&1; echo "dub128-c512 rc=$?"
echo "== VRAM peaks / draft reserve =="
for f in results/*mtp-n3-68k-dub128*.summary.json; do
  python3 - "$f" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); print(d['label'], d['outcome'], d['peaks']['vram_mib'])
PY
done
grep -hE 'sched_reserve|compute buffer' /tmp/a5-dub128.log | tail -4
echo "== gates (vs post-reboot baseline) =="
python3 scripts/ab_compare.py "$(ls -t results/*postreboot-mtp-n3-68k.summary.json|head -1|sed 's/\.summary\.json$//')" "$(ls -t results/*mtp-n3-68k-dub128.summary.json|head -1|sed 's/\.summary\.json$//')" | tail -6
python3 scripts/ab_compare.py "$(ls -t results/*mtp-n3-68k-dub128.summary.json|head -1|sed 's/\.summary\.json$//')" "$(ls -t results/*mtp-n3-68k-dub128-c512.summary.json|head -1|sed 's/\.summary\.json$//')" | tail -6
