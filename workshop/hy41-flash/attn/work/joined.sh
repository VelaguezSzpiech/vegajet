#!/bin/bash
# joined.sh cpu | build | gpu    (cpu and build through ../../light.sh; gpu only through card.sh)
set -eu
cd /srv/dev/projects/hy41-flash/attn/src
O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O
export HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
test -f "${HY41_PART1%/*}/VERIFIED-PART1"
if [ "$1" = cpu ]; then
  F="-std=c++20 -O2 -w -march=native -ffp-contract=off -DHY41_EMU -I. -x c++"
  for f in tests/hy41_joined_control tests/hy41_joined_control2 tests/hy41_beside_control tools/hy41_joined_probe tests/test_hy41_q8s_struct_cpu; do g++ $F -c $f.cpp -o $O/obj/$(basename $f)_emu.o; done
  g++ $O/obj/test_hy41_q8s_struct_cpu_emu.o $O/obj/hy41_beside_control_emu.o $O/obj/gguf_reader.o -o $O/struct_cpu
  g++ $O/obj/hy41_joined_{control,control2,probe}_emu.o $O/obj/hy41_beside_control_emu.o $O/obj/gguf_reader.o -o $O/joined_cpu
  nice -n 19 $O/struct_cpu $HY41_PART1
  exec nice -n 19 stdbuf -oL $O/joined_cpu
fi
D=$O/mod/joined; mkdir -p $D
if [ "$1" = build ]; then
  G=$O/cmake/generated
  test $G/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt
  test $O/obj/hsaco_gate.o -nt $G/hsaco_gates.inc
  test $O/vj_hy41_q8s_struct.hsaco -nt ops/kernels/vj_hy41_q8s_struct.hip
  g++ -std=c++20 -O2 -w -ffp-contract=off -I. -I$G -Iinclude -I/usr/include/libdrm tools/hy41_joined_probe.cpp $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $O/joined_gpu
  cp $O/mod/beside/{vj_hy41_step,slice,vj_hy41_q8s_attn,vj_kfd_base,vj_hy41_beside}.hsaco $O/vj_hy41_q8s_struct.hsaco $D/
  python3 -B tools/vj_strict_gate.py --max-vgpr 48 --src ops/kernels/vj_hy41_q8s_struct.hip $D/vj_hy41_q8s_struct.hsaco
  python3 -B ../../flow/src/tests/check_hy41_roles_isa.py $D/vj_hy41_q8s_struct.hsaco
  g++ -std=c++20 -O1 -I. -I$G ../work/gatecheck.cpp $O/obj/{hsaco_gate,grid_planner,vram_planner,hsaco_bundle}.o -o $O/beside_check
  cd $D; $O/beside_check *.hsaco
  for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS
elif [ "$1" = gpu ]; then export VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1; exec stdbuf -oL $O/joined_gpu $D
fi
