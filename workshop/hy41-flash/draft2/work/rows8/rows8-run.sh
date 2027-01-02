#!/bin/bash
# rows8-run.sh NAME   Card run of @rows8 on edits.i32 in one load of eng34 (branch hy41/draft2-rows8, base 1e9e7784).
# Arms: entry 0 = plain release arm (O8), entry 1 = same arm + @rows8 (two 4-row lists per copied round, k=8).
# ONLY the coordinator starts it.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft2/eng34; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; n=$1; [ -n "$n" ] || exit 2
cd $R/draft2/work || exit 1; . ./climb9-vars.sh
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
echo "d8176f4bb5e87168ec5800dadaba3ffe8dfd593144f9b6493c55dcc9b4f43b38  $O/hy41_engine" | sha256sum -c --quiet || { echo "not the program that was checked"; exit 3; }
python3 -B $R/draft2/work/rows8/rows8-verdict.py --selftest > /dev/null || exit 3
ENG=(--model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16
  --code-list $O/one-base.txt,$O/k-attn.txt,$O/k-en3.txt,$O/k-walk.txt,$O/k-en3-rt.txt,$O/k-exp.txt,$O/k-one.txt
  --draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80 --rest 0
  --arm "$O8,$O8@rows8" --case edits:$R/draft2/work/edits.i32:300:)
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -le 50 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not at 50 C or less within 15 minutes: not started"; exit 6; }
setsid ./pwlog.sh cards/$n-power.txt < /dev/null > /dev/null 2>&1 &
$R/card.sh -d "Does running two four-row passes in one submit speed up copy-edit decoding while keeping every token and logit exactly the same" -m exact -c 0,1,2 -t 180 $n -- \
  env VJ_HY41_LOAD=fast VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/draft2/work/warm50.sh $R/memguard.sh 20 $O/hy41_engine "${ENG[@]}"
r=$?; [ $r = 0 ] || { echo "run ended with $r: no verdict"; exit $r; }
python3 -B $R/draft2/work/rows8/rows8-verdict.py cards/$n.log | tee cards/$n.verdict; exit ${PIPESTATUS[0]}
