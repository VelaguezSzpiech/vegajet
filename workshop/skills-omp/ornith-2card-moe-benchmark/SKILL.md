---
name: ornith-2card-moe-benchmark
description: "Benchmark a 122B MoE (Ornith/qwen35moe) on two gfx906 MI50s with llama.cpp layer split at full context, including the GPU-lock handover and the expert-kernel A/B"
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Ornith 122B on 2x MI50: benchmark procedure

Use when measuring Ornith-1.5-122B (arch `qwen35moe`) or any 45-55 GB MoE on the two MI50s, or when asked "[quote removed]".

## 0. Non-negotiables

- **Full context.** Runs use the model's full window (`--ctx-size 262144`), not 4K/32K. A 4K *prompt* is fine. Reporting a 4K-context number as the result is wrong.
- **One GPU owner.** Hold `run/gpu.lock` inside a script process (`flock -w N run/gpu.lock bash script.sh`), never `exec 9>lock; flock 9` in an interactive shell.
- Never clear `run/TRIPPED` / `run/NO-GPU-STOP`; refuse to start when either exists.
- Cap 150 W, guard `mi50-guard.service` active, junction <= 90 C. `vifte` owns it8686 pwm4 on this box (CoolerControl is inactive) and does ramp under load.

## 1. Free the cards

Flash-Next production is a **systemd user unit** and takes both cards:

```bash
systemctl --user stop strata-flash-next.service   # stopping the container alone is not enough
sleep 6; rocm-smi --showmeminfo vram | grep Used # expect <100 MB per card
```

Restore afterwards with `systemctl --user start strata-flash-next.service`.

## 2. Pick the file

| file | dense | GB/token | note |
|---|---|---:|---|
| `$MNT/d/LocalAI/models/ornith122b-iq3xxs-b/` | Q8_0 | 7.05 | densest, slowest (34.1 t/s on 2 cards) |
| `$MNT/ai-active/LocalAI/models/ornith122b-ad-d4/` | Q4_K + Q6_K head | 4.68 | **speed pick**, quality gate passed |
| `.../ornith122b-ad-d5/` | Q5_K | 5.27 | half the quality loss, ~13% more bytes |

## 3. Run it

llama.cpp container, both cards, layer split, every expert resident (no `--n-cpu-moe`):

```bash
sudo -n docker run -d --name ornith-2card --device=/dev/kfd --device=/dev/dri --ipc=host \
  --ulimit memlock=-1 --network host --user 1000:1000 --group-add 992 --group-add 44 \
  -e HSA_OVERRIDE_GFX_VERSION=9.0.6 -e HIP_VISIBLE_DEVICES=0,1 -e ROCR_VISIBLE_DEVICES=0,1 \
  -v $MNT/d/LocalAI/models:/models:ro --entrypoint /app/llama-server \
  xxdoman/llama-mi50-rocm7.2:v5 -m <gguf> -ngl 99 -sm layer -ts 0.5,0.5 -t 16 \
  -c 262144 -ctk q8_0 -ctv q8_0 -fa on -ub 2048 -b 4096 --jinja -np 1 --host 127.0.0.1 --port 8090
```

q8_0 KV at 262144 costs ~3.5 GB total, so 45.2 GB of weights + KV fits in 68.7 GB.

Measure decode from `/completion` `timings.predicted_per_second` with `cache_prompt: false`. Keep `prompt + n_predict < n_ctx` or the server returns HTTP 400 (the first attempt failed exactly this way).

## 4. The expert-kernel A/B (the one real lever)

```bash
HIP_VISIBLE_DEVICES=0 build-iq/bin/test-ornith-iq-moe   # furnace tree, GPU0 only
```

Read **batch=2**, not batch=1: stock 158.5 GB/s, `GGML_CUDA_IQ_MOE_FAST=1` 212.9 (+34%), v3 176.1, v4 129.6, v5 62.9. v1 is slower at batch=1 and still wins end to end. v3 fails correctness at batch 4. **Never trust the microbenchmark alone** — confirm with a model-level run.

Server A/B: `GGML_CUDA_IQ_MOE_FAST=1` + `--spec-draft-n-max 2` (50.03 t/s) vs stock no-MTP (41.9).

## 5. What is already exhausted

- `build-npc` (no peer copy): +2.6%, not the claimed 10-12%.
- `HSA_ENABLE_INTERRUPT=0`, `ROC_CPU_WAIT_FOR_SIGNAL=0`, `AMD_DIRECT_DISPATCH=1`: noise.
- Tensor split: no better than layer split, very jittery.
- Memory clock pinned: -28%.
- DFlash drafter: <1% acceptance.
- ROCm 10.1 / 7.2 builds: rc=127 on this host (missing runtime).

Remaining headroom in llama.cpp is ~3%. 60 t/s needs the q36 engine with pipelined verify windows.

## 6. Record

`python3 scripts/bench_record.py run --id <UTC>-<session>-<slug> --session <id> --purpose ... --context 262144 -- flock ...`, then `result --verdict`. Keep the file identity in every row: a 34 t/s IQ3_XXS-B number and a 50 t/s D4 number are not comparable.
