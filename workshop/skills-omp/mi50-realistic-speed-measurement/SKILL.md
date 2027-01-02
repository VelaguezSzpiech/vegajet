---
name: mi50-realistic-speed-measurement
description: "[quote removed]"
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Measuring realistic local-model speed on the MI50 box

Use when asked "[quote removed]", "is this real speed", or to squeeze a local model.

## 1. Preflight (never skip)

- `systemctl is-active mi50-guard.service`, no `run/TRIPPED`, `run/NO-GPU-STOP`, `run/THERMAL-TEST-STOP`.
- Cap: `rocm-smi --showmaxpower` must be ≤ 150 W. Blower: it8686 `fan4_input` > 1000 RPM.
- VRAM free: `rocm-smi --showmeminfo vram`; anything above ~2 GB used means another owner.
- `ss -H -ltn "sport = :8090"` and `:8080` free.

## 2. Free the cards correctly

`strata-flash-next.service` is a **systemd USER unit** with `Restart=always`. Killing its process just
respawns it. Stop the unit:

```bash
systemctl --user stop strata-flash-next.service
sudo -n docker ps --format '{{.Names}}'   # expect only unrelated containers
rocm-smi --showmeminfo vram | grep Used  # expect < 100 MB per card
```

Restore with `systemctl --user start strata-flash-next.service` and wait for `/v1/models` on :8080
(~2 min: 46.8 GiB of experts load at ~1.4 GiB/s, then the expert cache fills).

## 3. Take the lock inside a script

`flock -w N run/gpu.lock bash your-script.sh` — never `exec 9>run/gpu.lock; flock 9` in the interactive
shell, it leaks the lock. Coordinate with peers via `STATUS.md` (post GPU FREE) and `peer_send`.

## 4. Reuse the owner's harness

`~/Desktop/strata-tp-work/src/ornith-fast/` (another session's workstream) has:
`serve_run.sh <label> <model> -n 6 --temp 0 --ctx-tokens N -- <server args>` (starts llama-server on :8090,
runs `serve_bench.py`, stops it) and `bench_matrix.sh <label> <model> layer [ENV=VAL]` (llama-bench
`-p 512 -n 128 -d 0,4096`). Read their README/NOTES first; do not edit their tree, report findings to them.

## 5. Context and prompt sizes

- **Context must be the model's full window** (`CTX=262144` for Ornith/Flash-Next), not 32K. KV at q8_0
  for 262144 positions is ~3.5 GB total.
- Engine number: ~4K prompt. Realistic number: ~16K prompt with tool schemas, because attention over 16K
  costs ~20 % of decode (Ornith: 46.75 → 37.22 t/s).

## 6. Report three numbers, never one

1. decode t/s at a small prompt (engine capability);
2. decode t/s at a realistic 16K agentic prompt (what the user feels);
3. cold vs cached TTFT — prompt caching is what makes agent sessions usable (34.2 s → 0.22 s).

## 7. Record it

`scripts/bench_record.py run --id <UTCstamp>-<session>-<slug> ... -- <cmd>`, then always
`bench_record.py result --id ... key=value --verdict "..."`. A run with no result keys is flagged
"done but no results" even when it failed; record the failure facts (`http_status=400 decode_tps=0`).

## 8. Traps that produced wrong numbers

- `prompt + n_predict > n_ctx` → HTTP 400 with no decode. Leave ≥512 tokens of headroom.
- No `--spec-draft-n-max` means MTP is **off**; label every row with it.
- Never compare across builds or days: the "+19 % kernel gain" was really +5.6 % same-build
  (`build-iq` with the kernel off equals `build-hip`).
- Kernel microbenchmarks at batch 1 mislead: `GGML_CUDA_IQ_MOE_FAST=1` is slower at batch 1 but +34 % at
  batch 2; v3 fails correctness at batch 4; v2/v4/v5 are slower everywhere.
- `build-npc` is +2.6 %, HIP env switches are noise, ROCm 10.1/7.2 builds cannot run on this host (rc=127).
- PCIe: read the **root port** (`<pci-43>`, `<pci-46>`), not the endpoint. Card 45 is Gen3 x8, card 48 x16;
  the endpoints' 16 GT/s x16 is the internal bridge.
