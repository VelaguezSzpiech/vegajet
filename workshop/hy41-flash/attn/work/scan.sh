#!/bin/bash
# scan.sh cpu | build | sim NAME [ENV=..] | gpu    striped index scan, old against new (cpu, build through ../../light.sh or heavy.sh; gpu only through card.sh)
set -eu; O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O; cd /srv/dev/projects/hy41-flash/attn/src-scan; m=$1; shift
case $m in
cpu) clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -DHY41_EMU_ONE_THREAD -DVJ_HY41_STRIPE_INDEX -DPROBE='"tools/hy41_scan_probe.cpp"' -Itests/hy41_hip_emu -I. -o $O/emu_scan tests/test_hy41_attn_emu.cpp -pthread -Wno-everything
  exec env "$@" timeout ${LIMIT:-300} taskset -c 0-5 nice -n 19 stdbuf -oL $O/emu_scan kernels ;;
build) export ROCM_PATH=${ATTN_ROCM:-/opt/rocm-6.4.1}; $ROCM_PATH/bin/hipcc -std=c++20 -O2 -ffp-contract=off -march=native -I. -o $O/hy41_scan_probe tools/hy41_scan_probe.cpp -Wno-everything ;;
sim) n=$1; shift; exec env SIM_MEET=1 SIM_WORKERS=4 REPEAT=0 CARDS=1 SUMMARY=/srv/dev/projects/hy41-flash/attn/work/scan-$n.json "$@" /srv/dev-bulk/builds/hy41/attn/lin/sim5/forecast $O/hy41_scan_probe $O/vj_hy41_stripe_index.hsaco ;;
gpu) exec stdbuf -oL $O/hy41_scan_probe $O/vj_hy41_stripe_index.hsaco ;;
esac
