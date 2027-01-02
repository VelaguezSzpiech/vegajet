---
name: multi-gpu-arm-campaign-pitfalls
description: "Checklist of silent failure modes that invalidate multi-GPU llama.cpp measurement arms (wrong binary from a copied release config, pre-lock verification window, JSONL and timeout artifacts) and how to detect each"
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Multi-GPU arm campaign pitfalls

Use before running any tuning arm against a copied/patched engine release on
workstation. Each item below has silently produced wrong numbers.

## 1. Confirm the binary the arms actually use
The launcher reads `BIN` from a config file (`native.env`) that is copied with the
release and still points at the ORIGINAL release's `build/bin`. Patching the kit and
building a new tree therefore proves nothing about which engine runs.

- Detect from the live process: `pgrep -af llama-server` must show the new tree's
  `build/bin/llama-server`.
- Symptom of failure: newly added switches measure identical to baseline
  ("inert") because that build has no such code.
- `BIN=... bash kit/flint.sh` does NOT override: `flint.sh` does `set -a; source
  CONFIG`, which reassigns BIN afterwards. Author a separate config file
  (`q8.env`) containing BIN/RUNTIME/ENGINE_MODE and point `MI50_CONFIG` at it.
- Keep the qualified Q4 release untouched; never repoint its config.

## 2. The launcher's pre-lock window
`run_flint.sh` verifies the target/draft artifacts (`prepare_dflash verify`, a full
hash of a 42 GB GGUF, ~60-80 s) BEFORE `exec 9>run/gpu.lock; flock -n 9`. During
that gap another session's `flock -n` legitimately succeeds.

- Consequence: lock probes and idle-VRAM checks are evidence, never permission.
  Only an explicit handback message from the owning session authorises a start.
- Also do not fire on "sustained idle": a peer's inter-arm gap can exceed 90 s
  while the next engine loads.

## 3. Harness artifacts that look like model failures
- `omp -p --mode json` emits JSONL; `json.load` fails with "Extra data". Parse line
  by line or post-process.
- A follow-up task killed by its timeout can leave a half-written test file
  (SyntaxError). That is a harness artifact: re-run the FIRST task's code against
  pristine tests (`cp -r <workspace>/tests`) before judging the model.
- Count objective results (`unittest` exit code, test count), not the agent's prose.

## 4. Reporting discipline
- Report engine-reported values only (`prompt eval time`, `n_gen`/`tg`, `draft
  acceptance`, `cached n_tokens`, peak `mem_info_vram_used`).
- State load time separately: a 600 s window minus ~72 s load is the usable budget.
- Record confounders (e.g. a peer capping power mid-load) instead of dropping the
  arm.
- Background processes launched with nohup inside a tool call do not survive;
  use the harness's supervised long-running job support.
