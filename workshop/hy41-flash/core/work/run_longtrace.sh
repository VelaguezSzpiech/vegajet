#!/bin/bash
# Stamped 200000-position striped trace, 5 steps, q8s+stripecore on seeded real 1200-token cache rows (repeated text stand-in).
R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/core; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs
exec env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $O/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --mod $O/mod --context 1048576 --router-bf16 --seed-cache $O/seed-long1200.bin --check-bounds --profile --profile-case p200 --arm q8s+stripecore --case-start 200000 --case p200:zeros=1:5:
