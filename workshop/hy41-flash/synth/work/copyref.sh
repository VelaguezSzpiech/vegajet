#!/bin/bash
# copyref.sh   plain base (gu64) writes the reference for the two repeat texts of lane ffn; waits until the drafted run is in the queue or done
R=/srv/dev/projects/hy41-flash; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; . $R/synth/src/tools/hy41_base.sh
for i in $(seq 200); do grep -q $'\tdraft2\tfull1\t' $R/CARD-LOG.tsv && break; gpuq status 2>/dev/null | grep -q hy41-draft2-full1 && break; sleep 15; done
cd $R/synth/work; mkdir -p /srv/dev-bulk/builds/hy41/synth/dumps/copyref
VJ_LANE=synth exec $R/card.sh -d "The present best variant writes two answers with much repeated text, to judge whether copying from the text can replace guesses" -m exact -c 0,1,2 -t 175 copyref -- \
  env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $BASE_ENGINE --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --table-copy $BASE_TABLE_COPY --mod $BASE_MOD --context 2048 --router-bf16 \
  --out /srv/dev-bulk/builds/hy41/synth/dumps/copyref --code-list $BASE_PACK --arm $BASE_ARM --case copyedit:$R/ffn/work/copy/copyedit.i32:300: --case toolloop:$R/ffn/work/copy/toolloop.i32:300:
