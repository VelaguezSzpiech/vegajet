#!/bin/bash
# slin.sh cpu | build | sim NAME | gpu      (cpu, build through ../../light.sh; gpu only through card.sh)
set -eu
cd /srv/dev/projects/hy41-flash/attn/src
O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O; D=$O/mod/slin; mkdir -p $D
export HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
test -f "${HY41_PART1%/*}/VERIFIED-PART1"
case $1 in
cpu)
  F="-std=c++20 -O2 -w -march=native -ffp-contract=off -DHY41_EMU -I. -x c++"
  for f in tests/hy41_joined_control tests/hy41_joined_control2 tests/hy41_beside_control tests/hy41_split_lin_control tools/hy41_lin_probe; do g++ $F -c $f.cpp -o $O/obj/$(basename $f)_emu.o; done
  g++ $O/obj/hy41_joined_{control,control2}_emu.o $O/obj/hy41_lin_probe_emu.o $O/obj/hy41_beside_control_emu.o $O/obj/hy41_split_lin_control_emu.o $O/obj/gguf_reader.o -o $O/slin_cpu
  exec timeout ${LIMIT:-900} taskset -c 0-5 nice -n 19 stdbuf -oL $O/slin_cpu ;;
build)
  G=$O/cmake/generated
  test $G/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt; test $O/obj/hsaco_gate.o -nt $G/hsaco_gates.inc
  test $O/vj_hy41_lin.hsaco -nt ops/kernels/vj_hy41_lin.hip; test $O/vj_hy41_lin.hsaco -nt ops/kernels/vj_hy41_beside.hip
  g++ -std=c++20 -O2 -w -ffp-contract=off -I. -I$G -Iinclude -I/usr/include/libdrm tools/hy41_lin_probe.cpp $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $O/slin_gpu
  cp $O/mod/beside/{vj_hy41_step,slice,vj_hy41_q8s_attn,vj_kfd_base,vj_hy41_beside}.hsaco $O/vj_hy41_lin.hsaco $O/vj_hy41_split_lin.hsaco $D/
  python3 -B tools/vj_strict_gate.py --max-vgpr 64 --src ops/kernels/vj_hy41_lin.hip $D/vj_hy41_lin.hsaco
  python3 -B ../../flow/src/tests/check_hy41_roles_isa.py $D/vj_hy41_lin.hsaco
  g++ -std=c++20 -O1 -I. -I$G ../work/gatecheck.cpp $O/obj/{hsaco_gate,grid_planner,vram_planner,hsaco_bundle}.o -o $O/beside_check
  cd $D; $O/beside_check *.hsaco
  for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS ;;
sim) export VJ_GPU_DEVICES=0 VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 SIM_WORKERS=4 REPS=1 ROUNDS=1 POS=${POS:-14} SUMMARY=/srv/dev/projects/hy41-flash/attn/work/slin-$2.json
  exec timeout 900 taskset -c 0-5 /srv/dev/projects/irongate/sim/forecast $O/slin_gpu $D ;;
gpu) export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1; exec stdbuf -oL $O/slin_gpu $D ;;
esac
