#!/bin/bash
# cut-run.sh NAME   Top-k sweep with quality gate and timing: exact (release kernels, 208-byte SplitLastKA) vs @cutx16 (sanity, cut kernels, must be bit-exact) vs @cutx10 vs @cutm95@cutr20@cutx10.
# One load, 3 cards, no draft. REF = first arm (exact, no @cut, release modules from draft2/eng31 = 1e9e7784, code list nx-attn-en3 = plain 147.9 arm).
# Cut arms use the separately named *_cut kernels (224-byte CutSplitLastKA, skip in gu/down) and the cut code list @site3.
# GEN cases print continuation tokens and token-to-token timing; KL cases: first arm greedy reference, later arms teacher-forced on the reference tokens,
# print mean/median/p95/max KL(ref||cand), top-1 agreement, NLL(next). Run lands in decode3/work/cards/NAME.log because we cd into decode3/work.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/cut2; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines; H=${C%%@*}; Z=@ahead@two@ram@mix@query@last@trips
ARM=$H+downsl+engram3@card@lines@site2$Z@gate1@t2last@t2qk@in16@soon@t2out
ARMC=${ARM/@site2/@site3}
A0=$ARM
A1=$ARMC@cutx16
A2=$ARMC@cutx10
A3=$ARMC@cutm95@cutr20@cutx10
cs=(--case en:$G/en.i32:64: --case code:$G/code.i32:64: --case de:$G/de.i32:48: --case tool:$G/tool.i32:48: --case copyedit:$R/ffn/work/copy/copyedit.i32:32: \
    --case klen:$G/en.i32:32::kl --case klcode:$G/code.i32:32::kl --case klde:$G/de.i32:32::kl --case kltool:$G/tool.i32:24::kl --case klcopy:$R/ffn/work/copy/copyedit.i32:16::kl)
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -le 58 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not at 58 C or less within 15 minutes: not started"; exit 6; }
cd $R/decode3/work
mkdir -p cards
setsid $R/draft2/work/pwlog.sh cards/$n-power.txt < /dev/null > /dev/null 2>&1 &
exec $R/card.sh -d "Decode top-k sweep: exact routing against confidence-gated dynamic top-10 experts, same text and quality gate" -m exact -c 0,1,2 -t 180 $n -- \
  env VJ_HY41_LOAD=fast VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --rest 500 \
  --quality-ref $O/qref-$n --code-list $O/nx-attn.txt,$O/nx-attn-en3.txt,$O/nx-attn-en3-cut.txt,$O/one-base.txt --arm $A0,$A1,$A2,$A3 "${cs[@]}"
