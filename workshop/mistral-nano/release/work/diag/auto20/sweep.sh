set -eu
src=$(realpath ../../../src)
export TMPDIR="$PWD" OMP_NUM_THREADS=1
nice -n15 python3 -B /srv/dev-bulk/vj-ds41-swarm/fast_lab/autotune_hsaco.py --offline-only --jobs 1 --max-vgpr 40 --src "$src/ops/kernels/m5n/vj_m5n_once20.hip" --grid '{"M5N_ONCE_AUX":[3,0,2],"M5N_ONCE_UNROLL":[1,2]}' --hipcc-flag="-iquote$src" --hipcc-flag="-I$src/ops/kernels/m5n" --hipcc-flag="-std=c++17" --work-dir "$PWD"
