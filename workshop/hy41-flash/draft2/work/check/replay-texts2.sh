#!/bin/bash
# replay-texts2.sh K   arms and texts of texts2-run.sh on the CPU, slide K: flow, launches, addresses, kept lists against merged ones; no kernel is computed. Log check/replay-texts2-K.log
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/split9/engrt; W=$R/split/work/dt; cd $R/draft2/work; L=$PWD/check/replay-texts2-$1.log; date > $L; sha256sum $O/obj/hy41_engine.o $O/replay >> $L
G=$R/ref/work/golden; W2=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; sed -n '/^C=/,/^D=/p' texts2-run.sh > check/armstexts2.sh; . check/armstexts2.sh; export TMPDIR=$O
VJ_HY41_LOAD=fast VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=${2:-1} SLIDE_K=$1 CWSR=20930560 MODINDEX=$W/index-rt.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/heavy.sh timeout 1500 $O/replay --model $W2/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W2/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/one-base.txt,$O/k-attn.txt,$O/k-en3.txt,$O/v-gu53.txt,$O/k-en3-rt.txt "${D[@]}" --arm $A "${cs[@]}" >> $L 2>&1; echo "rc=$?" >> $L
grep -aE "address check|refused|FAULT|FATAL|FAIL|^rc|rror" $L | cut -c1-240 | tail -12
