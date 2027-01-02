#!/bin/bash
# engine4 (real), then the stand-in engine from the same source
/srv/dev-bulk/builds/hy41/synth/real26/build8.sh; cd "$(dirname "$0")"; ./build_engine.sh && ./build.sh; echo fixbuild rc=$?
