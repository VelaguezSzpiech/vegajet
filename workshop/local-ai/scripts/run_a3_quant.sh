#!/usr/bin/env bash
# A3: quant screen Q2_0 vs IQ3_XXS, MTP n3, 8K interleaved, then 68K for the IQ3 arm.
# Prompts: the existing 3-turn 8K fixture (each turn is a separate decode sample; F64a's
# multi-prompt requirement is only partly met — repeat arms q2-rep/q2-rep2 bracket the IQ3 arm).
set -u
cd $HOME/local-ai
DRAFT="--spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3"
COMMON8="--mode server --mixed --split 42,6 --ctx 10240 --cap 200 --request results/flash-20261108-8k.request.json"
Q2=$AI_MODELS/flash-next/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
IQ3=$AI_MODELS/flash-next-iq3xxs/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
EXTRA="--moe-cache-mib 0 -ub 1024 -ctk q8_0 -ctv q8_0 $DRAFT"

cap=$(cat /sys/class/drm/card0/device/hwmon/hwmon7/power1_cap)
[ "$cap" = 200000000 ] || { echo "ABORT cap=$cap"; exit 1; }
pgrep -f 'scripts/guard.py' >/dev/null || { echo "ABORT guard down"; exit 1; }
[ -s $MNT/d/LocalAI/models/flash-next-iq3xxs/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ] || { echo "ABORT IQ3 missing"; exit 1; }

run() { # label model ncmoe
  python3 scripts/mi50-flash-test.py $COMMON8 --label "$1" --model "$2" --ncmoe "$3" --extra "$EXTRA" \
    > "/tmp/a3-$1.log" 2>&1; echo "== $1 rc=$? =="; sleep 40
}
run q2-mtp-rep  "$Q2"  5
run iq3xxs-mtp  "$IQ3" 13
run q2-mtp-rep2 "$Q2"  5

p() { ls -t results/*"$1".summary.json 2>/dev/null | head -1 | sed 's/\.summary\.json$//'; }
echo "== 8K gates =="
python3 scripts/ab_compare.py "$(p q2-mtp-rep)" "$(p iq3xxs-mtp)" | tail -6
python3 scripts/ab_compare.py "$(p q2-mtp-rep)" "$(p q2-mtp-rep2)" | tail -6
for l in q2-mtp-rep iq3xxs-mtp q2-mtp-rep2; do
  echo "-- quality $l"; python3 scripts/check_quality.py "$(p $l)" 2>&1 | tail -2
done

echo "== 68K follow-up (IQ3, ncmoe 15) =="
python3 scripts/mi50-flash-test.py --mode server --mixed --label iq3xxs-mtp-68k --model "$IQ3" \
  --ncmoe 15 --split 42,6 --ctx 73728 --cap 200 --request results/flash-20261108-68k.request.json \
  --extra "$EXTRA" > /tmp/a3-iq3xxs-mtp-68k.log 2>&1; echo "rc=$?"
python3 scripts/ab_compare.py "$(ls -t results/*postreboot-mtp-n3-68k.summary.json|head -1|sed 's/\.summary\.json$//')" "$(p iq3xxs-mtp-68k)" | tail -6
python3 scripts/check_quality.py "$(p iq3xxs-mtp-68k)" 2>&1 | tail -3
