#!/bin/sh
# Single-load 40-layer REAL-WEIGHT NemoChonk-Nano 95B benchmark & correctness check on 3x MI50!
# Packs V1 baseline (to seal), V3 across capital/prose/code (>= 220 tok/s check + token parity vs wins/full29),
# and full 40-layer V3 --profile into ONE 52 GB load (~45s load + ~3s total decode, cool_down between requests).
set -eu
W=/srv/dev-bulk/builds/m5n/neon220/work
BIN=$W/build_opt/vj_m5n_engine
GREAL=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4

cat > "$W/real40_v3.jsonl" <<'EOF'
{"id":"v1_base","ids":[1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 14603, 1460, 1327, 9056, 1398, 10188, 1063, 4],"max_new":65,"v2":0,"profile":0}
{"id":"capital_v3","ids":[1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 14603, 1460, 1327, 9056, 1398, 10188, 1063, 4],"max_new":128,"v2":1,"profile":0}
{"id":"prose_v3","ids":[1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 212988, 1320, 2906, 36842, 11564, 1327, 36636, 1460, 18677, 1046, 4],"max_new":160,"v2":1,"profile":0}
{"id":"code_v3","ids":[1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 19089, 1263, 19553, 2663, 1721, 13305, 1327, 1309, 23455, 131187, 3824, 1044, 1724, 1263, 9210, 3544, 3711, 1046, 4],"max_new":128,"v2":1,"profile":0}
{"id":"v3_prof","ids":[1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 14603, 1460, 1327, 9056, 1398, 10188, 1063, 4],"max_new":33,"v2":1,"profile":1}
EOF

timeout 220 "$BIN" --gguf "$GREAL" --layers 40 --devices 0,1,2 --vram-kernarg --prompts "$W/real40_v3.jsonl" > "$W/gpu_v3_real40.log" 2>&1
grep -E "VJ_M5N_RESULT|pre-baked|router packing|path rank 0|^=== rank 0|^  vj_m5n_" "$W/gpu_v3_real40.log"
