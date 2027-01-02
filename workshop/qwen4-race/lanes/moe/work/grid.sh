set -e
export TMPDIR=$PWD/tmp SIM_WORKERS=3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/moe; R=/srv/dev/opt/therock-7.12
F='-O3 -ffp-contract=off -std=c++20 -I../src'; H="--offload-arch=gfx906 -fuse-cuid=none $F -Wno-unused-value -x hip"
nice -n19 $R/bin/hipcc $H --genco grid.hip -o $O/grid.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/grid.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/grid.co
(cd ../src; VEGAJET_ROCM_PATH=$R nice -n19 python3 tools/vj_strict_gate.py $O/grid.co) > grid.gate
grep -E 'ideal|stride' grid.gate
nice -n19 g++ $F -DQ4_EMU grid.cpp -o $O/checkgrid
nice -n19 $R/bin/hipcc $H grid.cpp -o $O/grid -Wl,-rpath,$R/lib
for m in 9 16 17 30 32; do for fmt in 4 5; do nice -n19 $O/checkgrid $m 13 $((fmt==4?192:160)) $fmt $((m*2)); done; done
echo 'PASS 10 cases'
for m in 30 16; do for fmt in 4 5; do nice -n19 /srv/dev/projects/irongate/sim/forecast $O/grid $m 13 192 $fmt $((m*3)) >grid$m.$fmt 2>&1; done; done
