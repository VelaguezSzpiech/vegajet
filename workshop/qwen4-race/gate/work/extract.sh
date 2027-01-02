#!/bin/bash
# one guarded pass over both models (nice 19, 4 threads)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
G=/srv/dev/projects/qwen4-race/gate; D=/srv/dev-bulk/builds/m5n
cd $G/math_engine
nice -n 19 python3 -B tools/sample_weights.py nano --model nemochonk_nano_tp3 --source $MNT/ai-active/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf --header $D/engine/work/ref/gguf_head.bin --states $D/wins/work/div_prose_v16,$D/wins/work/div_code_v16,$D/wins/work/par40/ref --cache $G/work/cache
nice -n 19 python3 -B tools/sample_weights.py ds41 --model ds41_giga_fitq_tp3 --source $MNT/ai-active/models/deepseek/v4.1-flash-1214-giga-fitq --states /srv/ai/work/w12_verify_live/cpu_layers.pt --cache $G/work/cache
