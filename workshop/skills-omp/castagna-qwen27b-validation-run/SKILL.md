---
name: castagna-qwen27b-validation-run
description: "[quote removed]"
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Castagna Qwen3.8-27B validation window (2x MI50)

Use when running the Qwen27B protocol on workstation. Controller:
`$MNT/coding/projects/qwen-mi50/bench-controller/author_suite_v3.py`; protocol:
`corrections/06-PROTOCOL-v3.md`.

## Preconditions (never infer permission)
- Explicit owner release message with evidence (~20 MB VRAM, no `/dev/kfd` users, 150 W caps,
  guards active, no `run/TRIPPED` / `run/NO-GPU-STOP`). A free lock or idle card is NOT permission.
- Verify yourself before acquiring: `flock -n` probe on `run/gpu.lock`, `fuser -s /dev/kfd`,
  sysfs `mem_info_vram_used` + `power1_cap`, `systemctl is-active mi50-guard vifted`, heartbeat age.
- Disarm any previously armed timed runner before a manual start (`pkill -f run-window-*.sh`),
  or it fires a second window after you finish.
- One window per authorization. A failed stage ends it; do not re-acquire to retry.

## Frozen invocation shape

```sh
cd $HOME/local-ai
TOKEN=<owner release msg id>
QWEN_GPU_RELEASED="$TOKEN" QWEN_ALLOW_POWER_WRITE=1 python3 scripts/bench_record.py run \
  --id "$(date -u +%Y%m%dT%H%MZ)-<session>-qwen-protocol-v3" --session <session> --kind benchmark \
  --model $MNT/ai-active/LocalAI/models/castagna-qwen38-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --model $MNT/ai-active/LocalAI/models/castagna-qwen38-27b/MTP/mtp-Qwen3.8-27B-Q4_0.gguf \
  --engine <engine dir> --config <protocol.md> --flags "..." \
  -- env QWEN_GPU_RELEASED="$TOKEN" QWEN_ALLOW_POWER_WRITE=1 \
     python3 $MNT/coding/projects/qwen-mi50/bench-controller/author_suite_v3.py <out> \
       --engine-dir <engine dir> --split layer --mtp 2 --ctx 65536 --port 18123 \
       --window 720 --cleanup-reserve 120 \
       --first-request-timeout 240 --request-timeout 120 --release-token "$TOKEN"
```

Stages run **S2 → S1 → S3** under one lease and one 720 s clock (600 s work + 120 s cleanup).
Config carries the frozen per-stage table: S2 layer/100 W, S1 **tensor + AR_DIAG/150 W burst**,
S3 layer/100 W. Stage ceilings are individual maxima; their sum exceeds 600 s on purpose.

## Traps that each cost a run
- **`--model` is `action="append"`**: `--model A B` pushes B into the REMAINDER and the wrapper
  execs the `.gguf` (EACCES). Use two flags.
- **Controller gate needs `QWEN_GPU_RELEASED` in the env**, not just `--release-token`.
- **Never wrap `start-native.sh` in an external `flock run/gpu.lock`** — the launcher self-locks.
  v3 sets `QWEN_OWNERSHIP=external` so the controller owns the lease.
- **`bench_record` creates the run directory before invoking the controller.** Refuse only a dir
  already holding *results* (`response-*`, `record.json`, `summary.json`).
- **Per-stage logs**: v3 writes `server-<STAGE>.log`. A stage that reads a flat `server.log`
  raises FileNotFoundError after the previous stage succeeded (this cost S1 its evidence once).
  Each stage result must carry `evidence['log']`; nothing downstream reconstructs the path.
- **A stage exception must become that stage's FAIL result**, never an escaped exception: an
  escaped exception deletes the stage from `record.json` while the engine log still holds the
  evidence. Also verify stop-on-failure exists — earlier code launched S3 after a failed stage.
- **Power helper is dangerous**: `PowerControl` must refuse writes without
  `QWEN_ALLOW_POWER_WRITE=1`; a write-capable default silently set both cards 150→100 W during a
  CPU-only phase. Read sysfs caps after any offline suite.
- **Never edit a shared append-only log with `open(p,'w').write(open(p).read()…)`**: Python
  truncates before the read returns; this emptied `results/benchmarks.md`. Read into a variable,
  then write; or use `cat >>`.

## Evidence the protocol produces (and how to recover it)
- Split mode from the engine's own `SPLIT_MARKER context=target|mtp_drafter split_mode=…`
  (patched build). Absence of the tensor warning is NOT proof of layer. Note `n_devices` counts
  model device entries — tensor mode shows `n_devices=1` because the Meta device covers both GPUs.
- S1: `stage=` records under `GGML_CUDA_AR_DIAG=1`. On this host capability is
  `can_access=0` both directions, and `ok = can01 && can10` gates every later stage, so
  `enable`/`inbox_alloc`/… can never appear — that absence is the answer, not a truncation.
- S2: 20 hash-verified author payloads, greedy, 200 max, cache off. Report both conventions:
  author `sum n / sum ms`, engine `(n-1)/ms`. Do NOT infer tokens/cycle as `1+accepted/drafted`;
  the engine's own `mean len` is the figure.
- If the collector died, read `server-<STAGE>.log` directly: `slot print_timing` gives prompt/eval
  ms, acceptance and mean len, and the trailing sections show whether cleanup or a crash ended it.

## Handback (immediately, before any analysis)
Kill only your own process group (escalate TERM→KILL), reap, verify VRAM ≈20 MB/card, no
`/dev/kfd` users, caps restored, lock free; message the next owner with that evidence. Record a
verdict for **every** attempt (pre-launch aborts are INVALID, not failed stages).

## Reporting
Keep separate: structural completeness, diagnostics, performance, real-task acceptance. Do not
call two point estimates statistically different without variance. Update CHECKLIST/plan and
`results/benchmarks.md` in the same step that produces a number.

## Next cost question (prepared, not yet run)
Layer mode at 100 W = 32.46 ms/token; at mean len 2.484 that is 81.5 ms per draft+verify cycle for
~19 GB read (~233 GB/s, ~23 % of one card's peak). Attribute it with one explanatory
`rocprofv3 --kernel-trace` parsed by `bench-controller/decode_cycle_attribution.py`
(`--decode-ms --tokens --cycles --wall-ms`) before changing any kernel.
