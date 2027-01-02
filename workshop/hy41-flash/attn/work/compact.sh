#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/attn/src
O=/srv/dev-bulk/builds/hy41/attn; export TMPDIR=$O
export HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
test -f "${HY41_PART1%/*}/VERIFIED-PART1"
export PATH=/opt/rocm-6.4.1/llvm/bin:$PATH
for p in window sparse; do
  n=vj_hy41_$p
  python3 -B tools/vj_strict_gate.py --max-vgpr 84 --src ops/kernels/$n.hip $O/$n.hsaco
  python3 -B ../work/check.py $O/$n.hsaco $O/$n.isa
  ../../heavy.sh clang++ -std=c++20 -O2 -march=native -ffp-contract=off -fno-stack-protector -DHY41_EMU -DHY41_REAL_PROBE -DPROBE="\"tools/hy41_${p}_probe.cpp\"" -Itests/hy41_hip_emu -I. -o $O/real_$p tests/test_hy41_attn_emu.cpp core/gguf_reader.cpp -pthread -Wno-everything
  for part in 0 2; do
    ../../heavy.sh nice -n 19 ionice -c3 env PART=$part stdbuf -oL $O/real_$p kernels
  done
done
echo 'PASS compact real probes'
