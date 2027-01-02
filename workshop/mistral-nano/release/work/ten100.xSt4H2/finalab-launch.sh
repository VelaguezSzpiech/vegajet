#!/bin/bash
set -euo pipefail
gpuq verify
umask 077
model=(/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf)
exec ./finalab --kernels ./finish/run --gguf "${model[0]}" --devices 0,1,2 --shortlist 262144 --serve --spec mtp --prompt-cache 6144 --eos 2 --wide-verify --draft-map ../wave/freq64.ids --retain-two --share-prefix --max-k 2 --lanes 10
