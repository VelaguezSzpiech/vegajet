# DeepSeek-V4.1-Flash-1214 — GIGA 6,248E FITQ `t3/32` Recipe (3× MI50)

Reproducible keep-lists and packer wrapper for running DeepSeek-V4.1-Flash-1214 at **1M context (`1,048,576`) + `M=12` MTP** inside **`<= 30.2 GiB/rank`** (`29.72 GiB/rank` budget) on 3× AMD MI50 32GB (`gfx906`).

## Included Files
- `model.fitq_t3_6248_pinned.vjscore` — Non-uniform `6,248`-expert keep-list (`96.92%` real 40L REAP saliency, `55/55` super-experts pinned)
- `mtp_keep44_optimal.vjscore` — Optimal `44`-expert DSpark draft keep-list
- `qronos/` — calibration factors of all 40 layers (7 MB) for `--q3-qronos`; the script uses them by default
- `pack_giga_fitq.sh` — Resumable 3× MI50 `--fitq-gpu` packer wrapper

## From the official weights to a running server

You need the official `deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint (475 GiB, revision 1589ebaad349), 87 GiB for the pack, and shards 47 and 48 (189 GiB) on a fast SSD while the server runs.

```bash
# 1. the packer
cmake -S . -B build-fitq-gpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON -DVEGAJET_FITQ_GPU=ON -DVEGAJET_ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
cmake --build build-fitq-gpu --target vj_fp8_pack
# 2. the pack, about an hour on three MI50; stops and resumes by itself
export VJ_SOURCE_DIR=/path/to/DeepSeek-V4.1-Flash-1214   # all 48 shards, config, tokenizer, encoding/
export VJ_ENGRAM_DIR=/path/to/engram                     # shards 47 and 48 under their own names
export VJ_OUT_DIR=/path/to/v4.1-flash-1214-giga-fitq
export VJ_ALLOW_GPU=1
./recipes/deepseek-v4.1-flash-1214/pack_giga_fitq.sh
# 3. engine and server (http://127.0.0.1:8080/v1, model ds41; loading takes about 3.5 minutes)
./vegajet-run build deepseek
./vegajet-run serve deepseek --model "$VJ_OUT_DIR" --engram "$VJ_ENGRAM_DIR"
```

Live on 2026-12-22, one run each: prose 111 tokens/s, code 112 to 140, short chats 105 to 138. The server needs 41 GiB of free host RAM. It stops at 72 C memory or 82 C junction. Its prompt cache in `state/deepseek/prefix-cache` holds prompts and answers; delete the folder to clear it.

See [docs/DEEPSEEK-V41-MI50-RECIPE.md](../../docs/DEEPSEEK-V41-MI50-RECIPE.md) for the full architecture, hardware budget, Stage 3B healing, and daily-driver serving guide.
