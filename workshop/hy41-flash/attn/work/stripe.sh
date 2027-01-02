#!/bin/bash
# stripe.sh build | smoke | gpu    striped score core on three cards, tools/hy41_stripe_probe.cpp (build through ../../light.sh, the others only through card.sh)
set -eu
O=/srv/dev-bulk/builds/hy41/attn; D=$O/mod/stripe; export TMPDIR=$O
cd /srv/dev/projects/hy41-flash/attn/src
case "$1" in
build) mkdir -p $D
  bash ../work/build.sh stripe_core -ffp-contract=off
  cp /srv/dev-bulk/builds/hy41/balance/stripe4/mod/vj_hy41_stripe{,_index}.hsaco /srv/dev-bulk/builds/hy41/core/mod/{vj_hy41_step,vj_kfd_base}.hsaco $O/vj_hy41_stripe_core.hsaco $D/   # step without balance's gather kernels
  bash ../work/time.sh > /dev/null
  g++ -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm tools/hy41_stripe_probe.cpp $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $O/stripe_gpu
  python3 -B tools/vj_strict_gate.py --max-vgpr 64 --src ops/kernels/vj_hy41_stripe_core.hip $D/vj_hy41_stripe_core.hsaco
  python3 -B ../../flow/src/tests/check_hy41_roles_isa.py $D/vj_hy41_stripe_core.hsaco
  (cd $D; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
  $O/stripe_gpu $D --dry;;
smoke) export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1; exec stdbuf -oL $O/stripe_gpu $D --smoke;;
gpu) export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1; exec stdbuf -oL $O/stripe_gpu $D;;
esac
