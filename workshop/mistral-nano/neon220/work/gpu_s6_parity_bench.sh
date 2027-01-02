#!/bin/sh
# 3-card MI50 smoke:
#   1) 6-block synth6.gguf 39-tap oracle parity + host-KA vs --vram-kernarg A/B
#   2) 12-layer REAL weights (--layers 12, hits GD/G./GE/AE + full LM head) host-KA vs --vram-kernarg + --profile
set -eu
SRC=/srv/dev-bulk/builds/m5n/neon220/src
W=/srv/dev-bulk/builds/m5n/neon220/work
BIN=$W/build_opt/vj_m5n_engine
G6=/srv/dev-bulk/builds/m5n/engine/work/synth6.gguf
GREAL=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4

echo "=== 1) 3-card 6-block parity dump (strict default host-KA) ==="
rm -rf "$W/gpu_s6_got"
timeout 40 "$BIN" --gguf "$G6" --layers 6 --devices 0,1,2 --ids 1,2,3 -n 1 --dump "$W/gpu_s6_got"
python3 -B "$SRC/tools/m5n/m5n_oracle.py" cmp --ref "$W/emu_test/ref_s6" --got "$W/gpu_s6_got" --min-cos 0.998 -v
rm -rf "$W/gpu_s6_got"

echo "=== 2) 3-card 6-block decode A/B (host-KA vs --vram-kernarg) ==="
timeout 40 "$BIN" --gguf "$G6" --layers 6 --devices 0,1,2 --ids 1,1010 -n 65 > "$W/gpu_s6_hostka.log" 2>&1
grep -E "VJ_M5N_RESULT|pre-baked|rank .* on" "$W/gpu_s6_hostka.log"
timeout 40 "$BIN" --gguf "$G6" --layers 6 --devices 0,1,2 --vram-kernarg --ids 1,1010 -n 65 > "$W/gpu_s6_vramka.log" 2>&1
grep -E "VJ_M5N_RESULT|pre-baked|rank .* on" "$W/gpu_s6_vramka.log"

echo "=== 3) 3-card 12-layer REAL weights (host-KA vs --vram-kernarg + --profile) ==="
timeout 75 "$BIN" --gguf "$GREAL" --layers 12 --devices 0,1,2 --ids 1,1010 -n 65 > "$W/gpu_r12_hostka.log" 2>&1
grep -E "VJ_M5N_RESULT|pre-baked|router packing|rank .* on" "$W/gpu_r12_hostka.log"
timeout 60 "$BIN" --gguf "$GREAL" --layers 12 --devices 0,1,2 --vram-kernarg --ids 1,1010 -n 65 > "$W/gpu_r12_vramka.log" 2>&1
grep -E "VJ_M5N_RESULT|pre-baked|router packing|rank .* on" "$W/gpu_r12_vramka.log"
timeout 60 "$BIN" --gguf "$GREAL" --layers 12 --devices 0,1,2 --vram-kernarg --ids 1,1010 -n 33 --profile > "$W/gpu_r12_prof.log" 2>&1
grep -E "VJ_M5N_RESULT|^path rank 0|^=== rank 0|^  vj_m5n_" "$W/gpu_r12_prof.log"
