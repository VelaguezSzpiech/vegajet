#!/bin/sh
set -eu
W=/srv/dev-bulk/builds/m5n/neonprefill/work
M=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf
E="$W/build_w2/vj_m5n_engine --gguf $M --kernels $W/build_w2 --devices 0,1,2"
rm -rf "$W/got_real40_w2"
$E --prompts "$W/real40_w2_suite.jsonl" --chunk 32
