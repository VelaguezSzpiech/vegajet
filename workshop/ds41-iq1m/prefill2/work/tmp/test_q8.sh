#!/bin/bash
set -e
SRC=/srv/dev/projects/ds41-iq1m/prefill2/src
TMP=/srv/dev/projects/ds41-iq1m/prefill2/work/tmp
C=/opt/rocm-6.4.1
cp "$SRC/ops/kernels/vj_ds41_iq1m_tile_gemm.hip" "$TMP/tg_q8.hip"
python3 - << 'PY'
p = "/srv/dev/projects/ds41-iq1m/prefill2/work/tmp/tg_q8.hip"
s = open(p).read()
s = s.replace("constexpr unsigned K=VJ_TG_K,Q=K>8?4:8;", "constexpr unsigned K=VJ_TG_K,Q=VJ_TG_Q;")
s = s.replace("#define VJ_TG_DB_HALF (K>=16?8:(K>=8?4:(K>=4?2:1)))", "#define VJ_TG_DB_HALF (K>=16?(Q==8?4:8):(K>=8?4:(K>=4?2:1)))")
open(p, "w").write(s)
PY
for spec in "gu_q1_0_k16 41 0 16 8" "gu_iq1s_k16 19 0 16 8" "dn_q1_0_k16 41 1 16 8" "dn_iq1m_k16 29 1 16 8" "q5k_3072 1005 2 16 8" "q8_5120 8 2 16 8" "gu_q5k_k16 1005 0 16 8"; do
  set -- $spec
  name=$1; typ=$2; op=$3; k=$4; q=$5
  extra=""
  [ "$op" = "2" ] && extra="-DVJ_TG_XS=3088"
  [ "$name" = "q8_5120" ] && extra="-DVJ_TG_XS=5136"
  nice -n 19 $C/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I"$SRC" -I"$SRC/include" \
    -DVJ_TG_TYPE=$typ -DVJ_TG_OP=$op -DVJ_TG_K=$k -DVJ_TG_Q=$q $extra -DVJ_TG_NAME=vj_ds41_tile_$name \
    "$TMP/tg_q8.hip" -o "$TMP/tg_q8_${name}.b"
  $C/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    --input="$TMP/tg_q8_${name}.b" --output="$TMP/tg_q8_${name}.hsaco" --unbundle
  python3 "$SRC/tools/vj_strict_gate.py" --max-vgpr 64 "$TMP/tg_q8_${name}.hsaco" | grep -E "vj_ds41_tile_|FAIL|SPILL" || true
  $C/lib/llvm/bin/llvm-objdump --arch-name=amdgcn --mcpu=gfx906 -d "$TMP/tg_q8_${name}.hsaco" | awk -v n="$name" '
    /v_fmac_f32/ {fmac++} /s_load_dwordx4/ {sl4++} /s_load_dwordx8/ {sl8++} /s_waitcnt/ {wc++}
    END {printf "  ISA %-16s fmac=%d sl4=%d sl8=%d wc=%d\n", n, fmac, sl4, sl8, wc}'
done
