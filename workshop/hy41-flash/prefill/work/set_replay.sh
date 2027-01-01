#!/bin/bash
# set_replay.sh NAME climb81|mix|raw   one set of arms against the stand-in (made from draft2/work/bf-replay.sh); PROG, OUT (raw launches), INDEX, MORE from outside
R=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41/prefill/lists; O=/srv/dev-bulk/builds/hy41/decode3/climb8; G=$R/ref/work/golden; M0=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; T=$B/tmp/vars.set.$1.$2
grep -E '^(C|H|P|M|T|Y|F|D)=|KO=' $R/draft2/work/climb7-run.sh > $T; . $T; . $R/draft2/work/climb7-arms.sh; . $R/decode3/work/verify/climb8-arms.sh; export TMPDIR=$B/tmp
case $2 in climb81) A=$A8;; n7) A=$A7;; bf16) A=${N8/@spec8hsjkw/@spech};; mix) A=$N8,${N8/@spec8hsjkw/@spech},$N8;; esac; echo "ARMS $A"
VJ_HY41_LOAD=fast VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=1 LAUNCH_RAW=$OUT SLIDE_K=66 CWSR=20930560 MODINDEX=${INDEX:-$R/split/work/dt/index-rt.txt} VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 3000 $PROG --model $M0/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $M0/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 ${MORE:-} --router-bf16 --code-list $O/one-base.txt,$O/k-attn.txt,$O/k-en3.txt,$O/k-walk.txt,$O/k-en3-rt.txt,$O/k-exp.txt,$O/k-one.txt "${D[@]}" --arm $A --case code:$G/code.i32:240: --case en:$G/en.i32:240: 2>&1; echo "rc=$?"
