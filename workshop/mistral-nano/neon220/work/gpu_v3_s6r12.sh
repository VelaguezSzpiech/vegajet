#!/bin/sh
# Fast 3-card MI50 V3 verification & 12-layer real-weight A/B + profile (ONE 12L load, < 40s total!)
set -eu
SRC=/srv/dev-bulk/builds/m5n/neon220/src
W=/srv/dev-bulk/builds/m5n/neon220/work
BIN=$W/build_opt/vj_m5n_engine
G6=/srv/dev-bulk/builds/m5n/engine/work/synth6.gguf
GREAL=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4

cat > "$W/v3_ab.jsonl" <<'EOF'
{"id":"v1","ids":[1,1010],"max_new":65,"v2":0,"profile":0}
{"id":"v3","ids":[1,1010],"max_new":65,"v2":1,"profile":0}
{"id":"v3_prof","ids":[1,1010],"max_new":33,"v2":1,"profile":1}
EOF

echo "=== 1) 3-card 6-block V3 parity dump (39 oracle taps) ==="
rm -rf "$W/gpu_v3_s6_got"
timeout 40 "$BIN" --gguf "$G6" --layers 6 --devices 0,1,2 --v2 --ids 1,2,3 -n 1 --dump "$W/gpu_v3_s6_got"
python3 -B "$SRC/tools/m5n/m5n_oracle.py" cmp --ref "$W/emu_test/ref_s6" --got "$W/gpu_v3_s6_got" --min-cos 0.998 -v
rm -rf "$W/gpu_v3_s6_got"

echo "=== 2) 3-card 6-block V1 vs V3 A/B (--vram-kernarg, ONE load) ==="
timeout 40 "$BIN" --gguf "$G6" --layers 6 --devices 0,1,2 --vram-kernarg --prompts "$W/v3_ab.jsonl" > "$W/gpu_v3_s6_ab.log" 2>&1
grep -E "VJ_M5N_RESULT|pre-baked|path rank 0" "$W/gpu_v3_s6_ab.log" | head -n 35

echo "=== 3) 3-card 12-layer REAL weights V1 vs V3 A/B + V3 profile (--vram-kernarg, ONE load) ==="
timeout 100 "$BIN" --gguf "$GREAL" --layers 12 --devices 0,1,2 --vram-kernarg --prompts "$W/v3_ab.jsonl" > "$W/gpu_v3_r12_ab.log" 2>&1
grep -E "VJ_M5N_RESULT|pre-baked|router packing|path rank 0|^=== rank 0|^  vj_m5n_" "$W/gpu_v3_r12_ab.log"
