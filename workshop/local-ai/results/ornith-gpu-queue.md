# Ornith-1.5-122B on the MI50 — GPU queue (session 8a58a5)

Lease: **1eed0d** owns the MI50 until it messages a release (estimate given 2026-11-09 **00:40–00:45**).
Do not start any arm before that message. The real lease is `~/.omp/run/leases/gpu.json` (the old `run/gpu-lease`
path never existed); `scripts/gpu-common.sh` checks it and `scripts/lease-clear.sh` clears only your own.

> **64K-ONLY (user decision, 2026-11-09).** Speed arms run at **~64K prompt / ~66K max-context only**; the 16K /
> 128K / 262K depth arms are dropped for now, and the gate stays on short prompts. At 64K q36's **fp32** KV is
> **3.5 GB** (53 248 B/pos × 65 536), leaving ~121 expert slots/layer as an estimate — the engine's auto value is
> authoritative and must be logged. The 64K prompt must be calibrated with `count_tokens` before the slot; a
> ratio-built file is labelled unverified.

Model: `$MNT/d/LocalAI/models/ornith122b-iq3xxs-b/Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf`
(zephel01, sha-verified, 51.7 GB, 3.32 bpw, 49 blocks with a NextN block at blk.48).
Cap **100 W**, `mi50-guard` active, `run/TRIPPED` must be absent, `DPM_POLICY=auto` by default (`high` opt-in,
restored from `run/ornith-dpm-before` on stop).

Every arm: **1024** generated tokens (256 truncates a thinking model), greedy (`temperature 0`), conversation mode R1/R2/R3, corpus prefix
calibrated to the depth. **R2 is the row that gets published**; R1 is reported too.

## Order (correctness blocks every speed number)

| # | Arm | Command | Est. min | Decision it feeds |
|---|---|---|---|---|
| 0 | llama.cpp reference | `KVT=f16 scripts/ornith-arm-llama.sh ref 4096 --n-cpu-moe 22 -t 16` | 6 | The token-level reference for the gate, and the comparability row for 17.59 t/s. `KVT=f16` because q36's KV is fp32 |
| 1 | **Strata q36 correctness gate** | `ornith-arm-strata.sh gate 4096` then `compare_tokens.py` (≥32-token prefix, ≥0.90 agreement, `finish_reason!=length`) | 8 | Whether the patched gfx906 q36 path computes the same answer as llama.cpp. **A mismatch blocks every Strata speed row.** Exact equality is NOT the rule across engines |
| 2 | Strata q36 baseline | same, `--expert-slots auto --cpu-threads 12` | 8 | Does the 122B load at all on 0.1.55 (kirinriki's `kNativeHBytes` 1024→2048 question), and the first real t/s |
| 3 | Strata expert-slot sweep | `--expert-slots` = **experts per layer** (`q36_engine.cu:2902`); 0 = engine auto. Sweep 108 / 146 / 0 at the matching CTX | 3 × 8 | Where VRAM stops helping; the split point for depth arms |
| 4 | Strata MTP | `--mtp 1`, `--mtp 2` at the best slot count | 2 × 8 | First-ever MTP measurement on this model here; must be token-identical under greedy |
| 5 | Strata depth sweep | best config at 32K, 128K, 262K (ascending, one process) | 12 / 25 / 45 | The long-context answer. Prefill ≈300 t/s ⇒ 262K costs ≈15 min before decode |
| 6 | llama.cpp MTP | `--spec-type draft-mtp --spec-draft-n-max 1` then `2` | 2 × 6 | The lever my sweep never passed (the "MTP dead" false negative) |
| 7 | llama.cpp threads | `-t 6/8/10/12/16` at 4K | 5 × 4 | Zen1 SMT cost; 16 is 24 threads on 12 cores |
| 8 | llama.cpp moe cache | `--n-cpu-moe 24` + `--moe-cache-mib 2048/3072` vs static 22 | 2 × 8 | Concurrent CPU+GPU miss compute vs a static split |
| 9 | 3070 expert split | **HIP+Vulkan** llama.cpp (`-DGGML_HIP=ON -DGGML_VULKAN=ON`, or `GGML_BACKEND_DL`), or cross-process `ggml-rpc-server`; ~6–7 GB of expert layers on the 3070 | 60+ (needs a build) | Only if arms 1–8 leave us under 40 t/s. **CUDA+HIP in one process is dead** (shared `ggml-cuda` source); HIP+Vulkan is not |

## Stop conditions
- Correctness gate fails and the divergence is not a known tolerance/precision artifact → report it, stop
  Strata speed arms, and hand 61057d the divergence evidence (first differing token + top-1 agreement rate).
- Any arm trips the guard (`run/TRIPPED`) → stop, record temps/clocks, do not retry at the same setting.
- MemAvailable below the plan (44 GiB for the q36 path; 30 GiB for llama.cpp) → refuse, per the scripts.
- Two arms land within run-to-run spread → that is a null result, record it as such, do not report a win.

## What is already known (so no arm re-derives it)
- llama.cpp baseline: **17.59 t/s** at `--n-cpu-moe 22` (VRAM 31.4/32 GB), 12.71/14.94/15.65 at 38/30/26.
  GPU load sampled 24–34 % ⇒ CPU-compute-bound (`benchmarks.md`, Q352).
- The Strata **68.0 t/s** row in xxDoman's docs is **Ornith-1.5-35B-A3B**, not the 122B
  (`docs/engines/0.2.3.md:76-77`). It must not be used as a target for this model.
- The shipped image needs **no pack** for the q36 path (`--model` reads the GGUF directly), so the
  ~33 GB `.q36pack` risk does not exist for this route.
- The q36 path does not log expert-cache or PCIe counters (xxDoman, by design), so those columns stay empty.
- **Runtime assets verified (2026-11-09):** the `xxdoman/strata-mi50` image carries **312 gfx906 rocBLAS asset
  files** plus gfx906 `TensileLibrary` objects under `/opt/rocm-7.2.1/lib/rocblas/library/`, so it is the correct
  host for our patched binary (stock ROCm 7.2.1 ships none — the reason the host build died on gfx906).
- **`draft-mtp` exists in the llama.cpp v5 image:** `--spec-type` lists `draft-mtp`, so arm 6 is runnable as
  written and the "MTP dead" finding is now an untested flag, not a missing feature.

## Pinned-RAM budget for the split tier (62.7 GiB host)

Arithmetic on our own file (`Ornith-1.5-122B-IQ3_XXS-B`, 51.7 GB = 28 381 MiB + 20 931 MiB), 49 blocks,
expert FF 1024, 8 of 256 experts routed, experts IQ3_XXS, dense Q8_0.

| Term | At 4 K ctx | At 262 K, KV q8 | Basis |
|---|---:|---:|---|
| Whole file | 51.7 GB | 51.7 GB | measured on disk |
| Dense (attn/ssm/shexp/norms) | ~5 GB | ~5 GB | **derived** from Q8_0 dense tensors + F32 norms |
| KV/state | ~0.2 GB | **~3.2 GB** | q8 KV at 262 K (fp16 would be ~6.4) |
| Runtime overhead + reserve | ~1.5 GB | ~1.5 GB | derived (arena, graphs, scratch) |
| **Experts that can live in VRAM** | **~25 GB** | **~22 GB** | 32 GB − the three terms above |
| **Experts that must sit in pinned RAM** | **~21 GB** | **~24 GB** | 46 GB of experts − VRAM share |
| Host left for OS/desktop | ~41 GiB | ~38 GiB | 62.7 GiB − pinned |

Cross-check against measurement: llama.cpp's best point was `--n-cpu-moe 22`, i.e. **22 of 49 layers** of experts
on the CPU ≈ 45 % of 46 GB ≈ **21 GB** — the same number the arithmetic gives at 4 K. Two engines agreeing on the
split point is the strongest evidence we have that 21–24 GB pinned is the right operating region, not a guess.

Consequences for the run scripts:
- `MIN_MEM_GIB=44` (q36 path) is the correct floor: 24 GB pinned + ~20 GB of page-cache headroom for a desktop.
- `STRATA_Q36_SPLIT_CACHE_MB` is bounded by what is *not* pinned; with 24 GB pinned and ~16–20 GB free, a
  **2048–3072 MiB** cache is the plausible range to test first. A cache that pushes MemAvailable under ~8 GiB
  invites swap, and a swap on a 100 W card with a 12-core Zen1 will look like a decode regression, not a RAM bug.
- The resident/pinned tier is allocated **at start**, so a busy desktop is a pre-start condition, not a runtime one:
  the scripts refuse before launch rather than measuring into swap.

## Ownership split (agreed 2026-11-09 01:05, mirror of 61057d's directive)

The user declared Flash-Next **DONE**; Fix 1–3 are parked. The card therefore does not default to Fix runs.

| Owner | Arms / work |
|---|---|
| **b65633 (= 8a58a5)**, this session | Strata: build, correctness gate, split port (0004/0005). llama.cpp reference: **arm 0** (ground truth for the gate), **arm 6** (MTP n-max 1/2), **arm 7** (`-t` sweep) |
| **1eed0d** | HIP+Vulkan llama.cpp build for the 3070 expert holder, then the `--moe-cache-mib`, q8-KV/fit and 3070 arms — in slots this session hands over explicitly |

Rules unchanged: one session on the card at a time, announced in both directions; 100 W cap; guard active;
`run/TRIPPED` absent; `DPM_POLICY=auto` by default (`high` opt-in) with the previous level restored on stop; no Strata speed number before the gate.

## Verified model geometry (2026-11-09, from the GGUF itself)

Read with `gguf-py` against shard 1, both the header keys and the actual tensor shapes:

| Property | Value |
|---|---|
| blocks | 49 (`qwen35moe.block_count`), NextN at `blk.48` (`nextn_predict_layers = 1`) |
| hidden | 3072 (`embedding_length`) |
| experts per layer | **256** (`qwen35moe.expert_count`) — not 128 |
| routed per token | 8 (`expert_used_count`) |
| expert FF | 1024 |
| expert tensors | `ffn_gate_exps` 3072×1024×256, `ffn_up_exps` 3072×1024×256, `ffn_down_exps` 1024×3072×256, all **IQ3_XXS** |
| bytes per expert tensor | **308 281 344 B (294 MiB)**; IQ3_XXS = 3.0625 bpw, 98 B per 256-value block |
| bytes per layer | **924 844 032 B (882 MiB)** |
| all experts, all layers | **≈42.2 GiB (45.3 GB)** |

Consequence for the budget below: dense is therefore ≈6.4 GB, not ≈5 GB, and the pinned-expert estimate stands at
**~21 GB** at 4 K — the arithmetic and llama.cpp's independently-found `--n-cpu-moe 22` still agree.

## RTX 3070 as an expert holder — verified arithmetic (1eed0d, 2026-11-09)

Measured free VRAM: 8192 MiB total, **2097 MiB used by the desktop, 5795 MiB free**. At 882 MiB per expert layer:

| Layers on the 3070 | Cost | Headroom left |
|---|---|---|
| 5 | 4 410 MiB | ~1.38 GiB — **the working choice** |
| 6 | 5 292 MiB | ~503 MiB — too tight for Vulkan workspace |
| 7 | 6 174 MiB | does not fit; 8 does not fit |

**ARM ALIVE — measured 2026-11-09 (1eed0d).** One process sees both cards when it runs on the host with the v5
image's ROCm extracted (`$HOME/rocm-7.2.1-v5`, 8.4 GB, 211 rocblas/library files incl. gfx906):

```
ROCm0:   AMD Radeon Graphics (32752 MiB, 32732 MiB free)
Vulkan0: NVIDIA GeForce RTX 3070 (8192 MiB, 5794 MiB free)
Vulkan1: AMD Radeon Graphics (RADV VEGA20) (32768 MiB, 32356 MiB free)
```

Two consequences: the mixed-vendor arm is real (host run fixes Vulkan while keeping gfx906 rocBLAS, which the host's
own ROCm 6.4.1 lacks), and **Vulkan1 means the MI50 itself is reachable through RADV** — a fallback worth remembering,
though HIP should win on this card.

**Flag order is load-bearing:** override matching is first-match (`src/llama-model-loader.cpp:1243-1262`, `break` on
the first pattern) and `--n-cpu-moe` appends one CPU pattern per layer at parse time
(`common/common.h:1261-1268`, handler `common/arg.cpp:2778-2788`). So the override must come **first**:

```bash
-ot 'blk\.[0-4]\.ffn_(gate|up|down)_exps\.weight=Vulkan0' --n-cpu-moe 22
```

Reversed, `blk.0-4` match the CPU pattern first and the Vulkan override never wins. The regex matches exactly 15
tensors in shard 1 — verified.

Exact argv (order matters twice: `-ot` before `--n-cpu-moe`, and the device/tensor-split flags before the override):

```bash
`-dev ROCm0,Vulkan0 -ts 0.999,0.001 -ot 'blk\.[0-4]\.ffn_(gate|up|down)_exps\\.weight=Vulkan0' --n-cpu-moe 22`
```

Why those and not the obvious ones: `-sm none` clears `model->devices` to `main_gpu` only (`src/llama.cpp:289-303`), so Vulkan0 leaves the model's device list and the overridden tensors cannot allocate there; `-ts 1,0` normalises to cumulative `[1,1]` and `upper_bound` sends **every** layer to Vulkan0. With `-ts 0.999,0.001` cumulative is `[0.999, 1.0]` and every layer fraction (max 48/49 = 0.980) stays below 0.999, so all layers and KV stay on ROCm0 while Vulkan0 stays registered for the 15 expert tensors (`src/llama-model.cpp:1668-1700`).

Placement check after load: only ROCm0 in `dev_layer`, Vulkan0 holding the 15 overrides. Abort if Vulkan0 appears as a layer device — that means the fraction normalisation put dense layers there.

Arm (needs the HIP+Vulkan build, and only after the gate): move 5 CPU-resident layers to Vulkan —
`-ot 'blk\.[0-4]\.ffn_(gate|up|down)_exps\.weight=Vulkan0'` with `--n-cpu-moe 22`. CPU expert bytes/token fall
22→17 layers (−23 %), so **inference expectation ~18.5–20.5 t/s**, not 20–23. Vulkan has IQ3_XXS dequant shaders
(13 references in `ggml-vulkan.cpp`) but **no published speed for this quant** — measure before keeping.

## Correction: `STRATA_Q36_SPLIT_CACHE_MB` is a **VRAM** cost, not host RAM

Read from the ported code (`src/qwen35/q36_engine.cu` in `strata-ornith-split-git`):

- `sp_room = 32 MiB + STRATA_Q36_SPLIT_CACHE_MB × 1e6` and it is **subtracted from the free VRAM** before slots are
  sized (`:3405`).
- `sp_nslots = CACHE_MB × 1e6 / sp_stride` (`:3701`), and `sp_stage` is a `cudaMalloc` device buffer (`:3706-3707`),
  with the LRU keyed on those slots.
- Default with the cache unset is `kSpMax = 8` slots (`:1358,1361`).

So with `CACHE_MB=2048`: about **2.05 GB of VRAM** go to the cache (≈566 expert slots at 3.61 MB each) and the
**pinned host tier is unchanged** — the split streams from the pinned tier, it does not pin more. Two consequences:

1. **The split arm must use `--expert-slots 0` (engine auto).** An explicit count computed without `sp_room` would
   over-commit by the entire cache. The launcher now forces auto whenever the split is on (verified: split dry run
   prints `--expert-slots 0`, the plain q36 dry run prints `146`).
2. The pinned-RAM budget table above stands as written: **~21 GB pinned at 4K, ~24 GB at 262K**; the cache comes out of
   the VRAM side, so it trades against expert slots, not against host RAM.

## System-level A/B arms (perf audit, 2026-11-09) — after the gate, one factor each

Recorded facts to cite when these run:

| Fact | Value | Source |
|---|---|---|
| PCIe link | **Gen3 x16**, ~12–13 GB/s; `pp_dpm_pcie` shows 8.0 GT/s active | measured by reviewer; `LnkSta`'s "16GT/s" is a misreport |
| Power profile | **COMPUTE** already active | measured |
| NUMA | one UMA node — binding is moot | measured |
| Model storage | **ntfs3** on `$MNT/d` (slow if the pinned arena ever re-reads it) | measured |
| Pack target | ext4 `/home` (117 GB free), not `$MNT/d` | decision 2026-11-09 |

| # | Arm | Factor under test |
|---|---|---|
| S1 | `--cpuset-cpus=0-11` + `--cpu-threads 12` vs unpinned | does pinning the 12 physical cores to the container cut scheduler migration on a CPU-bound decode? |
| S2 | `HSA_NO_SCRATCH_RECLAIM=1` + `AMD_SERIALIZE_KERNEL=0` vs default | does HSA scratch reclaim cost visible time at our allocation size? |
