set -eu
src=$(realpath ../../src)
out=$(realpath ../banked)
rocm=/srv/dev/opt/therock-7.12
export TMPDIR="$PWD"
long_flag="-DM5N_LONG_SWARM -DM5N_PACKED -DM5N_LOAD_SSE2 -DM5N_TEN -DM5N_WIDE30 -DM5N_RADIX"
. ./splitbuild
cat abi.txt abi5.txt > allabi.txt
for f in "$out"/long20_vj_m5n_wave_*.co;do
 python3 -B "$src/tools/vj_strict_gate.py" --max-vgpr 40 --src "$src/ops/kernels/m5n/vj_m5n_wave_split.hip" --kernarg-map "$PWD/allabi.txt" "$f"
done
