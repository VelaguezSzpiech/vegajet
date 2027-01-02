#!/usr/bin/env bash
set -euo pipefail
sudo -n docker run --rm --name ornith-iq-build --memory 12g --cpus 4 \
  -v $HOME/local-ai/engines/strata-ornith-iq-candidate:/src \
  -v $HOME/src/strata-ornith-split-git/build-gfx906/_deps/strata_llamacpp-src:/llama:ro \
  -w /src --entrypoint /bin/bash strata-gfx906-builder:latest -lc '
cmake -S . -B build-gfx906 -G Ninja -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_QWEN35_GFX906=ON -DCMAKE_PREFIX_PATH=/opt/rocm-7.2.1 -DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP=/llama
cmake --build build-gfx906 --target strata iq_avx2_parity -j 4
'
