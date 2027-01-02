---
name: flint-q8-omp-arm-campaign
description: "Run a real-OMP validation/tuning arm for a locally built Flint Q8 multi-GPU profile on the 2x MI50 box: prerequisite build and provider wiring, bounded 600 s window under lease+guards, one real OMP coding task plus warm follow-up, objective test validation, and per-arm evidence for extension switches"
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Flint Q8 real-OMP arm campaign (2x MI50)

Use when a locally built quant profile must be judged by real OMP work rather than server benchmarks. No GPU work until the current owner sends an explicit "cards free" with VRAM/KFD/cap evidence — a momentarily free run/gpu.lock between another session's arms is NOT a release.

## 1. Prerequisites (CPU only, do these before taking a window)
- Deploy: copy the qualified release to a new dir, apply the project patches with `patch -p1` (pregenerated with `a/`...`b/` labels), build in the matched CPU-only builder container with no device mounts and an explicit `-DAMDGPU_TARGETS=gfx906 -DCMAKE_HIP_ARCHITECTURES=gfx906`. Capture `echo BUILD=$?` without pipes.
- Model: put the quant file on the active-AI SSD, not the test HDD — loading tens of GB from a spinning NTFS disk will consume the whole window. Verify size and digest exactly once; never re-hash an unchanged 42 GB file per run.
- Provider: `~/.omp`-style provider file with baseUrl pointing at the arm's port and model id equal to the server's `--alias`. Copy the fallback-chain config and empty the chains for that provider, so a failure cannot silently route to a cloud model and fake a local result.
- Harness: preflight (latches, guard services, heartbeat <5 s, both cards <512 MiB, both caps exactly 150 W), launch via the kit launcher so its own lease/guard checks apply, wait on `/health`, then run OMP.

## 2. One arm = one question
- Real task: a small repo fix that the workspace's own `unittest` suite can judge, run with `omp -p --mode json --model <provider>/<model> -e <provider.ts> --config <cfg> --tools read,edit,bash --thinking off --no-title --no-extensions --no-skills --no-rules --no-context-files`. Never substitute direct-server benchmark prompts, tiny max_tokens, or disabled reasoning.
- Warm arm: rerun with `--continue` and the same `--session-dir` so prefix reuse is measured, not assumed.
- Validate objectively afterwards: run the test suite in the arm workspace and record the exit code and pass count. A fast arm that leaves the task unfinished is a failed arm.
- Record per arm: task rc, wall seconds, tokens in/out, cache read, peak VRAM per card (sample sysfs every second), engine config lines (pipeline parallel, sched copies, n_ubatch, offload), and acceptance/draft stats.
- Change one switch per arm (or none for the control). Do not sweep combinations.

## 3. Window discipline
- Default 600 s per window with the project's sustained-power approval env; multiple windows are fine but each must answer a concrete question.
- Keep load time inside the window: measure it, print it, and keep task timeouts tight enough that the server is not killed mid-task.
- Always restart between arms unless the configuration change allows reuse; note explicitly whether a number is cold or warm.
- Clean up the process group and any port listener in a trap; then read back VRAM, `/dev/kfd` users and both caps, and send the handback with that evidence.

## 4. Judgement
- Useful completion and wall time are the authority; tokens/s is supporting detail.
- Label planned allocation numbers as estimates until allocator telemetry exists.
- Do not promote a faster-but-wrong arm; keep the serial qualified path as the fallback and never silently replace the production default.
