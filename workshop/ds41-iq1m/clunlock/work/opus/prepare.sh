#!/bin/bash
set -euo pipefail; cd /srv/dev/projects/ds41-iq1m/clunlock/work; export TMPDIR=$PWD/tmp
nice -n19 cmake -S ../src -B gbuild -DVEGAJET_CPU_ONLY=ON >/dev/null; nice -n19 cmake --build gbuild -j2 --target vj_hsaco_gate | tail -1
cd opus; rm -rf mod; mkdir mod; M=../../../clmega/work/mod/m6
cp $M/{vj_kfd_base,vj_ds41_iq1m_gu_m6z_f32_q1_0,vj_ds41_iq1m_gu_m6_f32_q1_0,vj_ds41_iq1m_gu_m1_f32_iq1s,vj_ds41_iq1m_down_m1_f32_q1_0,vj_ds41_iq1m_down_m1_f32_iq2xxs}.hsaco mod/
cp q1_gu.hsaco mod/vj_ds41_iq1m_gu_flat_f32_q1_0.hsaco; cp q1_dn.hsaco mod/vj_ds41_iq1m_down_flat_f32_q1_0.hsaco;
cp iq1s_flat.hsaco mod/vj_ds41_iq1m_gu_flat_f32_iq1s.hsaco; cp xxs_flat.hsaco mod/vj_ds41_iq1m_down_flat_f32_iq2xxs.hsaco
S=../../src/ops/kernels
for x in gu_flat_f32_q1_0:q1_flow down_flat_f32_q1_0:q1_flow gu_flat_f32_iq1s:m1_f32 down_flat_f32_iq2xxs:m1_f32; do python3 ../../src/tools/vj_strict_gate.py --src $S/vj_ds41_iq1m_${x#*:}.hip mod/vj_ds41_iq1m_${x%:*}.hsaco | tail -3; done
for f in mod/*.hsaco; do ../gbuild/vj_hsaco_gate $f | tail -1; done
(cd mod; for f in *.hsaco; do printf '%s %s %s\n' "$(sha256sum $f|cut -d' ' -f1)" "$(stat -c%s $f)" $f; done > SHA256SUMS)
nice -n19 g++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -I../../src -I../../src/include probe.cpp ../gbuild/CMakeFiles/vj_hsaco_gate.dir/core/hsaco_gate.cpp.o ../step/joint/obj/grid_planner.cpp.o ../step/pl2/obj/{ds41_iq1m_loader,gguf_reader,quant_repacker}.cpp.o -L/opt/rocm/lib -lamdhip64 -o probe
./probe --cpu $PWD/mod $PWD/fix/L0.bin $PWD/fix/L4.bin $PWD/fix/L9.bin
sed -e 's#iq1-down-offsets/p.json#iq1-flat-launch/p.json#' -e 's#offsets/#opus/#g'  ../offsets/gate.py > gate.py
python3 - <<'P'
s=open('gate.py').read(); a=s.index('for sym in ('); b=s.index(' obj=r/')
s=s[:a]+"for sym,f,w,gx,gy in (('vj_ds41_iq1m_gu_flat_f32_q1_0','vj_ds41_iq1m_gu_flat_f32_q1_0',256,24,36),('vj_ds41_iq1m_down_flat_f32_q1_0','vj_ds41_iq1m_down_flat_f32_q1_0',256,80,6),('vj_ds41_iq1m_gu_flat_f32_iq1s','vj_ds41_iq1m_gu_flat_f32_iq1s',256,96,36),('vj_ds41_iq1m_down_flat_f32_iq2xxs','vj_ds41_iq1m_down_flat_f32_iq2xxs',256,320,6)):\n grids=(gx*gy,)\n"+s[b:]; s=s.replace("opus/{sym}-{grid}.json","opus/{f}-{grid}.json"); open('gate.py','w').write(s)
P
python3 gate.py
python3 -I ../../../preflight.py $PWD/probe --run $PWD/mod $PWD/fix/L0.bin $PWD/fix/L4.bin $PWD/fix/L9.bin
