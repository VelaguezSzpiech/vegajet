#!/bin/bash
# replay-new.sh FORMS   the engine on the CPU stand-in on the common base (tools/hy41_base.sh). FORMS: @draft,@draft8h ... ; GEN, SLIDE_K, AT
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft/loop; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; cd $R/draft/src; source tools/hy41_base.sh; O=/srv/dev-bulk/builds/hy41/draft/loop
arms=$BASE_ARM; for f in ${1//,/ }; do arms=$arms,$BASE_ARM$f; done; mkdir -p $O/out-replay
cs=(--case tool:$G/tool.i32:${GEN:-8}:${AT:-} --case code:$G/code.i32:${GEN:-8}: --case en:$G/en.i32:${GEN:-8}:)
exec env -u VJ_ALLOW_GPU SLIDE_K=${SLIDE_K:-0} CWSR=20930560 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $O/replay --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy $BASE_TABLE_COPY --mod $O/mod --context 2048 --router-bf16 --code-list $BASE_PACK --draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors \
  --out $O/out-replay --arm $arms "${cs[@]}"
