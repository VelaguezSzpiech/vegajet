#!/usr/bin/env bash
set -euo pipefail
export OMP_SESSION_ID=ornith-loop-1109
source $HOME/local-ai/scripts/gpu-common.sh
gpu_preflight
for model in $MNT/d/LocalAI/models/ornith122b-iq3xxs-b/Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf $HOME/LocalAI-models/ornith122b-ad-iq3xxs-iq2s/Ornith-1.5-122B-AD-IQ3_XXS-IQ2_S.gguf $MNT/d/LocalAI/models/ornith122b-ad-iq2s-iq2xs/Ornith-1.5-122B-AD-IQ2_S-IQ2_XS.gguf; do
  echo "MODEL: $model"
  test -f "$model.ok"
  timeout --signal=TERM --kill-after=10 120 sudo -n docker run --rm --name ornith-numerical-parity --memory 4g --cpus 4 --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 -e HSA_OVERRIDE_GFX_VERSION=9.0.6 -v $HOME/local-ai/engines/strata-ornith-iq-candidate/build-gfx906/native_expert_parity:/probe/strata:ro -v $MNT/d/LocalAI/models:$MNT/d/LocalAI/models:ro -v $HOME/LocalAI-models:$HOME/LocalAI-models:ro --entrypoint /probe/strata xxdoman/llama-mi50-rocm7.2:v5 "$model" 0 48
  test ! -e $HOME/local-ai/run/TRIPPED
done
