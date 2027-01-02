#!/bin/bash
# replay.sh K   engine3's own object on the CPU stand-in, start address moved by K * 512 GB (0 = as always). No card, no /dev/kfd.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/synth/real26; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2
exec env -u VJ_ALLOW_GPU SLIDE_K=$1 CWSR=20930560 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $O/replay --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16 --code-list $O/pack-gu64.txt --arm $C+gu64@card@lines@site@ahead@two --case one:zeros=1:0: --case few:zeros=1:5: --case en:$G/en.i32:8: --stamp en:32:4 --twice 5,22,35
