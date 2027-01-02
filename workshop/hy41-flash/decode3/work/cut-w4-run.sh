#!/bin/bash
# cut-w4-run.sh NAME [W4LIST]   W4 trunk fake-quant through the teacher-forced gate against the exact reference saved by cut-run.sh (--quality-ref).
# Default W4LIST=trunk (all Q8 trunk tensors: q_a, kv_a, q_b, k_b, v_b, attn_gate, attn_output, routed_down/up, shared gate/up/down, dense ffn, engram_kv).
# Fake quant: signed 4 bit (-7..7), one scale per 32-value Q8_0 block, formula in core/hy41_loader.hpp pack_row (no W4 kernel).
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3/cut2; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1; W4=${2:-trunk}
(cd $O/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
QREF=$O/qref-cut2
[ -s $QREF/klref-klen.bin ] && [ -s $QREF/klref-klcopy.bin ] || { echo "quality reference $QREF missing: run cut-run.sh cut2 first"; exit 4; }
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines; H=${C%%@*}; Z=@ahead@two@ram@mix@query@last@trips
ARM=$H+downsl+engram3@card@lines@site2$Z@gate1@t2last@t2qk@in16@soon@t2out
cs=(--case en:$G/en.i32:64: --case code:$G/code.i32:64: --case de:$G/de.i32:48: --case tool:$G/tool.i32:48: --case copyedit:$R/ffn/work/copy/copyedit.i32:32: \
    --case klen:$G/en.i32:32::kl --case klcode:$G/code.i32:32::kl --case klde:$G/de.i32:32::kl --case kltool:$G/tool.i32:24::kl --case klcopy:$R/ffn/work/copy/copyedit.i32:16::kl)
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
m=; for i in $(seq 90); do m=$(hot); [ -n "$m" ] && [ "$m" -le 58 ] && break; m=; sleep 10; done
[ -n "$m" ] || { echo "cards not at 58 C or less within 15 minutes: not started"; exit 6; }
cd $R/decode3/work
mkdir -p cards
setsid $R/draft2/work/pwlog.sh cards/$n-power.txt < /dev/null > /dev/null 2>&1 &
exec $R/card.sh -d "W4 trunk fake-quant quality gate against the exact reference: same text, KLD and best-token agreement on five texts" -m exact -c 0,1,2 -t 180 $n -- \
  env VJ_HY41_LOAD=fast VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --rest 500 --w4-fake $W4 \
  --quality-ref $QREF --code-list $O/nx-attn.txt,$O/nx-attn-en3.txt,$O/nx-attn-en3-cut.txt,$O/one-base.txt --arm $ARM "${cs[@]}"
