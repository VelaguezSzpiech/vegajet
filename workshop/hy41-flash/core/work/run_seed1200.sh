#!/bin/bash
# Real 1200-token case with the fast first11 arm to dump real cache/key/screen seed for long-context tests.
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/core; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
exec env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --mod $O/mod --context 2048 --router-bf16 --dump-cache $O/seed-long1200.bin --arm ffn+dense+slice+site4+early+screen+q8attn+engram+grids --case seed:$R/core/work/long1200.i32:0:
