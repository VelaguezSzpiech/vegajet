# VegaJet v0.3.0 — Phase C (draft release notes)

**Status: draft, no tag.** Written for the VJ-313 gate from `git log --format='%s' 8bc6001..HEAD`
grouped by task id. The CPU column is what the branch's tests prove; the rig column is what the
gate night still has to produce. Phase C is a **code-complete release, not a qualified one**: four
of the eight headline features ship off by default or behind a flag, and the notes say which.

## What changes for a user

Nothing turns on by default that was not on in `v0.2.0`. The release adds optional decode
accelerators (suffix speculation, hot-expert promotion, persistent MoE), the first CPU-verified
pieces of XGMI collectives and pipeline parallelism, quantization formats below 4 bits, and a
portable appliance image. Every new path keeps the `v0.2.0` path reachable in one flag flip.

## By task id

| ID | Change on the branch | Evidence |
|---|---|---|
| VJ-300 | XGMI topology parser, ring selection, injectable peer transport, f32/f16 collectives, fake-KFD tests | **CPU-verified**; runtime map/copy adapter and the physical bridge **awaiting rig/hardware** |
| VJ-301 | XGMI bandwidth/latency qualification | **Not in this release** — needs the physical bridge and `ops/rig_jobs/VJ-301.sh` |
| VJ-302 | Suffix-decoding pool, governor and CPU tests, wired into the batch speculation seam (`--spec off\|suffix\|auto`, default off), lossless on the mock engine | **CPU-verified (host)**; the frozen-oracle `n_draft` hook is an **owner decision**, so the rig A/B is not scheduled |
| VJ-303 | SlimSpec draft head as an IR graph (`VJSLIMH1` sidecar), `sched::Drafter` adapter, `--spec slimspec` (default off), DSpark/D-Loop policy, opt-in AcceptMoE budget | **CPU-verified**: lossless against spec-off on the mock engine; a trained head and the frozen-engine hidden-state hook are **owner work** |
| VJ-304 | VJQ3/VJQ2 DOT8 formats, decoder, reference dot, quality gate, AutoPack `plan_sub4()`, `vegajet plan --sub4 --write-pack`, sub4 planes in the streaming materializer + `vj_pack_verify`, default-off promotion gate | **CPU-verified**; GPU sub4 kernels, `vj-eval` quality and measured bandwidth **awaiting rig** |
| VJ-305 | Weight-major union MoE schedule, bit-exact CPU reference against the token-major path, balance and bytes tests | **CPU-verified (plan)**; HIP kernel and rig A/B (`ops/rig_jobs/VJ-305.sh`, needs `VJ305_PERSISTENT=1`) **awaiting rig** |
| VJ-306 | Decayed hot-expert promoter with hysteresis and budget, leased sealed-ledger slot swaps, AutoCut CPU integration; Zipf +44 pp hit rate, zero uniform churn | **CPU-verified**; GPU DMA/repack refill and the rig A/B **awaiting rig** |
| VJ-307 | MI100 (gfx908) MFMA prefill kernels | **Not in this release** — hardware-only, `hw:mi100`, script `ops/rig_jobs/VJ-307.sh` exits 77 without an MI100 |
| VJ-308 | mkosi Live USB appliance recipe, `tools/live_build.sh`, 34 static tests | **CPU-verified (static)**; image build (mkosi) and the three-board boot matrix **awaiting rig** |
| VJ-309 | Vulkan device layer via dlopen, kernels (GEMV f32/Q8_0/Q4, RMSNorm, SwiGLU, softmax, embed, add/mul, RoPE, GQA attention + KV append), IR executor; a synthetic dense decoder's prefill + five decode steps match `ir/cpu.cpp` per tensor on lavapipe | **CPU-verified (lavapipe)**; RADV/gfx906 end-to-end and the model-backed bench **awaiting rig** |
| VJ-310 | Windows Vulkan caps probe script and its offline rejection tests, with a `hw:radeon-vii-windows` skip in `MANUAL_RUN.sh` | **CPU-verified (scripts)**; no Windows record — **not claimed** |
| VJ-311 | TCP + loopback transport, pipeline stage scheduler, emulated 10GbE conformance suite | **CPU-verified**; engine stage wiring (C311-5) and the two-rig run **awaiting hardware** |
| VJ-312 | gfx900 (MI25) fallback kernels | **Not in this release** — hardware-only, `hw:gfx900`, script `ops/rig_jobs/VJ-312.sh` exits 77 without an MI25 |
| VJ-313 | This gate (`docs/release/GATES.md` §3) | **Open** — the item table must be green or flagged |

## Flags and defaults

| Feature | Default | Turn on with |
|---|---|---|
| Suffix speculation | off | `--spec suffix` (lossless, mock-proven) |
| Persistent MoE megakernel | off | `VEGAJET_MOE_PERSISTENT=1` (kernel not in this release) |
| Hot-expert promotion | off | promoter flag + `ops/rig_jobs/VJ-306.sh` |
| Pipeline parallelism | off | C311-5 wiring |
| Vulkan backend | off | build `-DVEGAJET_VULKAN=ON`, `--backend vulkan` |
| VJQ3/VJQ2 sub-4-bit experts | off | `vegajet plan --sub4` |

## What is not claimed

- No throughput number is attached to suffix speculation, persistent MoE, promotion, PP or
  Vulkan: none of them has a rig run on this branch. The `v0.1.2` TP=3 scorecard stays the only
  measured configuration.
- XGMI and the MI100/MI25 paths are **code-complete only**; their scripts refuse to run without
  the matching hardware rather than substitute a fixture result.
- The appliance image boots in static tests, not on a board.

## Gate gaps blocking the tag

`docs/release/GATES.md` §3: perf (C5), the GPU regression JSON (C4), the commit gate's GPU build
(C1) and the item table (C7) have no artifact yet; VJ-302..311 are code-complete on this branch but
every one of them is still **unqualified** (rig run, owner hook, or hardware). CPU rows C3 plus the
common build/CTest run pass with `bash ops/rig_jobs/GATE_NIGHT.sh C`.
