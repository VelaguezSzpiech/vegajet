#!/usr/bin/env bash
set -euo pipefail
sudo -n docker run --rm --name ornith-iq-verify-build --memory 12g --cpus 4 -v $HOME/local-ai/engines/strata-ornith-iq-candidate:/src -v $HOME/src/strata-ornith-split-git/build-gfx906/_deps/strata_llamacpp-src:/llama:ro -w /src --entrypoint /bin/bash strata-gfx906-builder:latest -lc 'cmake --build build-gfx906 --target strata native_expert_parity native_grouped_parity iq_multi_parity -j 4'
