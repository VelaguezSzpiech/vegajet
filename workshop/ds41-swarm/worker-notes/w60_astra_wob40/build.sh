set -euo pipefail
export VJ_ALLOW_GPU=0 TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
exec 7<../locks/compile_slot0.lock 8<../locks/compile_0.lock 9<../compile_0.lock
flock 7; flock 8; flock 9
L=/srv/dev/opt/therock-7.12/lib/llvm/bin
python3 gen.py
for n in wob40_lean wob40_pipe wob40_batch; do
 ../fast_lab/compile_hsaco.sh "$PWD/$n.hip" "$PWD/$n.hsaco" --max-vgpr 40 2>&1 | tee $n.log
 $L/llvm-objdump -d --mcpu=gfx906 $n.hsaco > $n.isa
 /opt/rocm/llvm/bin/llvm-readelf -n $n.hsaco > $n.meta
 size -A $n.hsaco | grep .text
 grep -E 'v_mul_lo_u32|s_bfe_i64|flat_load' $n.isa || :
done
