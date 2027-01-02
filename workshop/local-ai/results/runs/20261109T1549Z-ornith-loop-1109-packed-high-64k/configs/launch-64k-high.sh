#!/usr/bin/env bash
set -euo pipefail
export OMP_SESSION_ID=ornith-loop-1109
export STRATA_SOURCE=$HOME/src/strata-ornith-9986
export TOKENIZER_DIR=$HOME/local-ai/run/ornith-assets/tokenizer
export STRATA_PYTHON=$HOME/src/strata-0.2.12/.venv/bin/python
export STRATA_ENGINE_BIN=$HOME/local-ai/engines/strata-ornith-iq-candidate/build-gfx906/strata
export PROMPTS=$HOME/local-ai/run/ornith-assets/prompts
export CTX=73728 T=12 MTP=0 MAXTOK=256
export STRATA_Q36_PACK=1
export STRATA_Q36_PACK_FILE=$HOME/LocalAI-models/ornith-q36pack/ornith-iq3xxs-b.q36pack
export STRATA_Q36_DTIME=1
export DPM_POLICY=high
export STRATA_Q36_PACK_STREAM=1
exec bash $HOME/local-ai/scripts/ornith-arm-strata.sh packed-stream-high 65536
