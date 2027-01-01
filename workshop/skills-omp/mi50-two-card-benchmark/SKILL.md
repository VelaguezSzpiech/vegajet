---
name: mi50-two-card-benchmark
description: "Run a safe, recorded 2-card MI50 inference benchmark on workstation when Flash-Next or Ornith owns the GPUs"
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Two-card MI50 benchmark

Use when measuring decode/prefill of a large model across both MI50s on this box.

## 1. Free the cards correctly

`strata-flash-next.service` is a **user** unit that auto-restarts and takes both cards.

```bash
systemctl --user stop strata-flash-next.service   # NOT kill: the unit respawns
sleep 6; rocm-smi --showmeminfo vram | grep Used  # expect <100 MB per card
fuser run/gpu.lock                                # must be empty
```

Do not start it again until your run ends; it holds `run/gpu.lock` for its whole lifetime.

## 2. Hold the lock inside a script process

`flock -w 900 run/gpu.lock bash my-run.sh` — never `exec 9<lock; flock 9` in an interactive shell, the fd leaks into the persistent shell.

Preflight inside the script: no `run/TRIPPED`, `run/NO-GPU-STOP`, `run/THERMAL-TEST-STOP`; `mi50-guard.service` active; `rocm-smi --showmaxpower` <= 150 W; VRAM free.

## 3. Launch llama.cpp on both cards

```bash
sudo -n docker run -d --name ornith-2card --device=/dev/kfd --device=/dev/dri \
  --ipc=host --ulimit memlock=-1 --network host --user 1000:1000 --group-add 992 --group-add 44 \
  -e HSA_OVERRIDE_GFX_VERSION=9.0.6 -e HIP_VISIBLE_DEVICES=0,1 -e ROCR_VISIBLE_DEVICES=0,1 \
  -v $MNT/d/LocalAI/models:/models:ro --entrypoint /app/llama-server \
  xxdoman/llama-mi50-rocm7.2:v5 -m <model> -ngl 99 -sm layer -ts 0.5,0.5 -t 16 \
  -c <ctx> -ctk q8_0 -ctv q8_0 -fa on -ub 2048 -b 4096 --jinja -np 1 --port 8090
```

- The image presets `HIP_VISIBLE_DEVICES=0`; override it or you get one card.
- Verify first: `--entrypoint /app/llama-server <img> --list-devices` must show two ROCm devices.
- Budget: 51.7 GB of weights / 2 = 25.9 GB per card; ~27.7 GB is actually free per card, so a 52 GB model barely fits. Use `q8_0` KV, not f16, at 64K+.
- **HTTP 400 on /completion** usually means prompt + `n_predict` > `n_ctx`. Size the prompt to `ctx - n_predict - 64`.

## 4. Measure and record

Wrap the whole run: `python3 scripts/bench_record.py run --id <UTC>-<session>-<slug> --session <id> --purpose ... --model ... --image ... --context ... -- flock -w 900 run/gpu.lock bash my-run.sh`.

Read timings from the response's `timings.predicted_per_second` (server-side), never from character counts. Use `cache_prompt: false` and a random tag per probe so three probes are independent.

## 5. Check the hardware during the run

From the run's `telemetry.csv`: junction must stay under 90 C (edge/HBM 80), `amd*_sclk_mhz` must not pin at 922/350 (the known clock collapse), and `fan_it8686.fan4_rpm` must ramp (vifted.service owns it now, ~1436 -> 3409 RPM).

## 6. Restore

`systemctl --user start strata-flash-next.service`, then confirm port 8080 answers and VRAM is back to ~63 GB.
