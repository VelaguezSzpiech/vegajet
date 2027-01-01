---
name: mi50-llamacpp-deploy-bench
description: "Proven procedure for deploying and benchmarking llama.cpp models on 2× MI50 gfx906: split-mode selection, community control stacks, checksum-gated launch, benchmark protocol, and known traps."
---

# MI50 (gfx906) llama.cpp deployment & benchmarking procedure

Measured procedure from workstation (2× MI50 32 GB, Threadripper 1920X), validated 2026-11-15.

## 1. Split-mode selection (the critical decision)

1. If the model fits on one 32 GB card (≈28 GB usable): **use single GPU** (`HIP_VISIBLE_DEVICES=0`). Fastest and simplest for ≤27B Q4-class models.
2. If it needs both cards: **use layer split** (`-sm layer`). Per-layer activation handoff only.
3. **Never default to tensor split** (`-sm tensor`) on this box: host-staged allreduce gates on the Gen3 x8 root port (<pci-45> ≈ 7.88 GB/s) and collapses decode ~3.7× (measured 7.1 vs 24.0 t/s on Qwen 27B). Only revisit after a proven direct-peer-access path exists.

## 2. Community control stacks (proven on this exact hardware)

- **xxDoman v5** (`xxdoman/llama-mi50-rocm7.2:v5`): llama.cpp b12128/a01dff9 + patched rocBLAS 5.2.0 (gfx906 GEMM kernels; stock ROCm ≥6.5 has none) + ROCm 7.2.1. Launch:
  ```
  docker run -d --device=/dev/kfd --device=/dev/dri --group-add 992 --group-add 44 \
    -v <models>:/models:ro -p 127.0.0.1:8011:8080 \
    -e HSA_OVERRIDE_GFX_VERSION=9.0.6 -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 \
    --entrypoint /app/llama-server xxdoman/llama-mi50-rocm7.2:v5 \
    -m $AI_MODELS/model.gguf -ngl 99 -c 32768 -np 1 -fa on --jinja --reasoning off \
    --temp 1.0 --top-p 0.95 --top-k 20 --host 0.0.0.0 --port 8080
  ```
- **ephyro flint-mi60** recipe: pinned llama.cpp commit inside mixa3607 gfx906 base; same env flags plus `ROC_ENABLE_PRE_VEGA=1 HSA_ENABLE_SDMA=0`.

## 3. Benchmark protocol (per B1/B3 discipline)

- Checksum-gate the GGUF before load; stage models on SSD ($MNT/h class), never the HDD that stalls in uninterruptible I/O.
- Verify offload: VRAM per card from sysfs (`mem_info_vram_used`); GPU1 must read ~21 MB when excluded.
- Correctness before speed: exact-response, strict JSON-schema, small code-gen (temperature 0). Note: Flint emits output in `reasoning_content` even with `--reasoning off` — count reasoning tokens separately, don't misread as empty output.
- Speed: warm-up + 5 repetitions, actual filled prompt tokens (not reserved context), report prefill/decode/e2e/VRAM/power separately. Record every run with bench_record.py.
- Expect single-card MI50 bands: Flint Q4 56-57 t/s decode short, −5% at 23K; Qwen 27B Q4 24 t/s.

## 4. Traps

- `killpg` verification is blind to zombies — check via `ps` states; verify server death by PID, not a pgrep pattern (orphans hold the GPU lease).
- bench_record refuses pre-created run dirs (never-reuse rule) — let it create them.
- Native real-OMP harness needs ≥900 s budget: prefill alone is ~56 s at 11K tokens.
- Container images may lack rsync/strings — use tar pipes and grep -a for binary checks.
- CMake ≥3.28 rejects the `hipcc` wrapper as CMAKE_HIP_COMPILER — use clang directly with `CMAKE_HIP_ARCHITECTURES=gfx906`.
