#!/bin/bash
# beside.sh cpu | build | gpu    (cpu and build through ../../light.sh; gpu only through card.sh)
set -eu
cd /srv/dev/projects/hy41-flash/attn/src
O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O
export HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
test -f "${HY41_PART1%/*}/VERIFIED-PART1"
if [ "$1" = cpu ]; then
  F="-std=c++20 -O2 -w -march=native -ffp-contract=off -DHY41_EMU -I."
  for f in tests/hy41_beside_control tests/hy41_beside_q8s tools/hy41_beside_probe; do g++ $F -x c++ -c $f.cpp -o $O/obj/$(basename $f)_emu.o; done
  g++ $O/obj/hy41_beside_{control,q8s,probe}_emu.o $O/obj/gguf_reader.o -o $O/beside_cpu
  exec nice -n 19 stdbuf -oL $O/beside_cpu
fi
D=$O/mod/beside; mkdir -p $D
if [ "$1" = build ]; then
  G=$O/cmake/generated
  test $G/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt
  test $O/obj/hsaco_gate.o -nt $G/hsaco_gates.inc
  test $O/vj_hy41_beside.hsaco -nt ops/kernels/vj_hy41_beside.hip
  g++ -std=c++20 -O2 -w -ffp-contract=off -I. -I$G -Iinclude -I/usr/include/libdrm tools/hy41_beside_probe.cpp $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $O/beside_gpu
  M=/srv/dev-bulk/builds/hy41/core/mod
  for f in vj_hy41_step slice vj_hy41_q8s_attn; do cp $M/$f.hsaco $D/; done; cp $M/vj_kfd_base.hsaco $D/
  cp $O/vj_hy41_beside.hsaco $D/
  python3 -B tools/vj_strict_gate.py --max-vgpr 64 --src ops/kernels/vj_hy41_beside.hip $D/vj_hy41_beside.hsaco
  python3 -B ../../flow/src/tests/check_hy41_roles_isa.py $D/vj_hy41_beside.hsaco
  g++ -std=c++20 -O1 -I. -I$G ../work/gatecheck.cpp $O/obj/{hsaco_gate,grid_planner,vram_planner,hsaco_bundle}.o -o $O/beside_check
  cd $D; $O/beside_check *.hsaco
  for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS
elif [ "$1" = gpu ]; then export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1; exec stdbuf -oL $O/beside_gpu $D
fi
