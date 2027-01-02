---
name: flint-v3-serving
description: "Operate the Flint v3 local model on workstation: start/stop via router or systemd, the never-run-flags-off rule, the self-locking-flock trap, full-context fallback, and dflash-dual launch"
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Flint v3 serving on workstation

## Start / stop
- Via OMP: just select model `flint` (provider `flint`); the router (127.0.0.1:8099) stops other engines and starts `flint-server.service` automatically.
- Manual: `systemctl --user start|stop flint-server.service` (CTX=262144, port 8016).
- Rollback to v2: `bash $HOME/local-ai/run/flint-59afbb/flint-v2-best.sh`.

## Never do
- NEVER run the v3 release with the four kernel flags off (GGML_CUDA_GFX906_MMVQ / GGML_CUDA_GFX906_GROUPED / GGML_CUDA_Q8_1_CACHE / GGML_CUDA_FLINT_AMAX_FUSE) — the stock MMVQ fallback returns garbage for q8_0/q5_K tail-row shapes (GOLDEN G-EN-09). The launcher pins all four to 1.
- NEVER wrap kit flint.sh in an external flock on run/gpu.lock — run_flint.sh self-locks it; the inner flock refuses and the server dies instantly.
- NEVER set MI50_TENSILE_LIBPATH to ~/gfx906-tensile-63 (SIGSEGV on 2nd-prompt prefill); bundled release runtime only.
- Keep GGML_CUDA_REPACK=0 (repack is ~1.6 t/s slower on this MoE + 25 s first-prompt spike).

## Full-context note
CTX=262144 is configured but not load-verified (~0.9 GiB headroom single card). If the first start OOMs: edit the unit's Environment=CTX=131072 AND the router ROUTES context to 131072 (both must match — the router compares backend n_ctx against ROUTES), daemon-reload, restart router. Commands in results/flint-v3-omp-integration-b66928.md §4.

## DFlash (optional 2nd-card speculation)
`PORT=8017 MI50_CONFIG=<v3>/native.env ... bash <v3>/kit/flint.sh dflash-dual` with DRAFT_MODEL=$MNT/h/ai-runtime-work-59afbb/flint-models/flint-dflash2-draft-q8_0-ownhead.gguf, DRAFT_SHA=090fa8e505514b9a4be89086edac33f1445c2f401cd3d1ffcf4045d0bfb1fc11, DRAFT_N_MAX=3, DRAFT_REQUIRE_OWN_HEAD=1, MI50_PYTHON=~/code/flint-validation-env-59afbb/bin/python. One smoke check passed (decode 98.8–111.6 t/s, acceptance 0.55–0.72). N_MAX=7 untested.

## Reference docs
- Full engine + lever + research history: results/flint-v3-complete-reference-b66928.md
- Operational quickstart: results/flint-v3-omp-integration-b66928.md
- Defect analysis: .omp/diagnoses/v3-mmvq-flagsoff-glu2-crash.md
