#!/usr/bin/env bash
# A4: gather-based QSA decode (QMEN4EXP_QSA_GATHER) A/B on b12171+gfx906.
# Arms: spec-off d131072 off/on, then 68K MTP n3 off/on. ABAB by label.
set -u
cd $HOME/local-ai
DRAFT="--spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3"
MC="--moe-cache-mib 0 -ub 1024 -ctk q8_0 -ctv q8_0"

# preflight
cap=$(cat /sys/class/drm/card0/device/hwmon/hwmon7/power1_cap)
[ "$cap" = 200000000 ] || { echo "ABORT cap=$cap"; exit 1; }
pgrep -f 'scripts/guard.py' >/dev/null || { echo "ABORT guard down"; exit 1; }

echo "== bench d131072, gather OFF =="
MI50_ENV="QWEN4EXP_QSA_GATHER=0" python3 scripts/mi50-flash-test.py --mode bench --mixed \
  --label a4-gather-off-d131k --ncmoe 6 --split 42,6 --depth 131072 --nbench 128 --pbench 0 --cap 200 > /tmp/a4-gather-off-d131k.log 2>&1; echo "rc=$?"
sleep 40
echo "== bench d131072, gather ON =="
MI50_ENV="QWEN4EXP_QSA_GATHER=1" python3 scripts/mi50-flash-test.py --mode bench --mixed \
  --label a4-gather-on-d131k --ncmoe 6 --split 42,6 --depth 131072 --nbench 128 --pbench 0 --cap 200 > /tmp/a4-gather-on-d131k.log 2>&1; echo "rc=$?"
sleep 40
echo "== server 68K MTP, gather OFF =="
MI50_ENV="QWEN4EXP_QSA_GATHER=0" python3 scripts/mi50-flash-test.py --mode server --mixed \
  --label a4-gather-off-mtp-68k --ncmoe 6 --split 42,6 --ctx 73728 --cap 200 \
  --request results/flash-20261108-68k.request.json \
  --extra "$MC $DRAFT" > /tmp/a4-gather-off-mtp-68k.log 2>&1; echo "rc=$?"
sleep 40
echo "== server 68K MTP, gather ON =="
MI50_ENV="QWEN4EXP_QSA_GATHER=1" python3 scripts/mi50-flash-test.py --mode server --mixed \
  --label a4-gather-on-mtp-68k --ncmoe 6 --split 42,6 --ctx 73728 --cap 200 \
  --request results/flash-20261108-68k.request.json \
  --extra "$MC $DRAFT" > /tmp/a4-gather-on-mtp-68k.log 2>&1; echo "rc=$?"

p() { ls -t results/*"$1".summary.json 2>/dev/null | head -1 | sed 's/\.summary\.json$//'; }
echo "== gates (bar 5) =="
python3 scripts/ab_compare.py "$(p a4-gather-off-d131k)" "$(p a4-gather-on-d131k)" | tail -6
python3 scripts/ab_compare.py "$(p a4-gather-off-mtp-68k)" "$(p a4-gather-on-mtp-68k)" | tail -6
echo "== quality (server arms) =="
python3 scripts/check_quality.py "$(p a4-gather-off-mtp-68k)" 2>&1 | tail -3
python3 scripts/check_quality.py "$(p a4-gather-on-mtp-68k)" 2>&1 | tail -3
