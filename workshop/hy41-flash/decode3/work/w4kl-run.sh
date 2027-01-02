#!/bin/bash
# w4kl-run.sh NAME W4LIST|none   Teacher-forced quality gate for 4-bit dense weights (simulated at load), exact release arm and release modules.
# First run with "none" saves the exact logits; later runs are compared with them (mean KL, best-token agreement).
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/w4gate; E=/srv/dev-bulk/builds/hy41/draft2/eng31; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1; W4=$2; QREF=/srv/dev-bulk/builds/hy41/decode3/w4gate/qref
(cd $E/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
fake=(); if [ "$W4" = none ]; then [ ! -e $QREF/klref-klen.bin ] || { echo "reference exists"; exit 4; }; else [ -s $QREF/klref-klcopy.bin ] || { echo "no reference yet"; exit 4; }; fake=(--w4-fake "$W4"); fi
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines; H=${C%%@*}; Z=@ahead@two@ram@mix@query@last@trips
ARM=$H+downsl+engram3@card@lines@site2$Z@gate1@t2last@t2qk@in16@soon@t2out
cs=(--case klen:$G/en.i32:96::kl --case klcode:$G/code.i32:96::kl --case klde:$G/de.i32:96::kl --case kltool:$G/tool.i32:96::kl --case klcopy:$R/ffn/work/copy/copyedit.i32:96::kl)
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -le 55 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not at 55 C or less within 15 minutes: not started"; exit 6; }
cd $R/decode3/work; mkdir -p cards
VJ_LANE=decode3 exec $R/card.sh -d "4-bit dense weights ($W4) against the exact reference on five texts: how often the best word changes and by how much" -m exact -c 0,1,2 -t 180 $n -- \
  env VJ_HY41_LOAD=fast VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $E/mod --context 2048 --router-bf16 --rest 0 "${fake[@]}" \
  --quality-ref $QREF --code-list $O/nx-attn.txt,$O/nx-attn-en3.txt,$O/one-base.txt --arm $ARM "${cs[@]}"
