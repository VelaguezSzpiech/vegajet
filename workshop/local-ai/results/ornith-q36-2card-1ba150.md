# Ornith q36 two-card engine — current status and historical investigation

## Current assessment — 2026-11-15, corrected by 68222e

**Read this section first.** The investigation below preserves earlier measurements and failed hypotheses; its original claims of a 232/42.5 ceiling, no MTP under layer split, no fully resident llama.cpp path, and a required new wave64 backend are superseded. They are not current recommendations.

| Question | Current evidence and limit |
|---|---|
| Does q36 run Ornith AD-D4 on both MI50s? | Yes: recorded GPU placement has 256/256 experts per layer and CPU_experts=0; later benchD/C/P and G-ref runs generated outputs. This is no longer a CPU-only vehicle. |
| Prefill improvement | Split expert MMQ measured 232.9 -> 287.0 tok/s at pp512 (+23%). It remains a candidate, not a settled quality adoption. |
| Approximately 500 tok/s? | Run `20261115T1044Z-68222e-pipe-no-sdma` measured **529.8 tok/s** at pp4096/chunk1024 with `HSA_ENABLE_SDMA=0`, hash/debug off, and logits bitwise equal to the saved serial reference. This is one correctness-run timing; repeated uncontaminated timing and real OMP acceptance remain pending. |
| Pipeline correctness | The pre-wait sync alone is insufficient: run `20261115T1034Z-68222e-fixed-pipe-c1024` failed at4096/chunk1024 (528.5tok/s, wrong logits/tokens). Serialized pipeline matched serial. Event-fence substitutions failed and were reverted. Disabling SDMA passed the failing case without losing speed; this is a runtime workaround, not proof of hardware repair or fully isolated driver cause. |
| Decode | benchC C7 (`--mtp 3`) measured65.4 tok/s, but its repetitive output inflated MTP acceptance; it is not real coding-agent throughput. Use `--mtp`, not the unsupported `--spec` spelling. |
| Adopted settings | Latest handoff reports `STRATA_DENSE_MMQ=1` + `--mtp 3`, split-MMQ and pipeline off. `ADOPTED.md` has stale earlier on-flags and is not reliable as a current config summary; revalidate before deployment. |
| Split-MMQ quality | Short G-ref median first divergence 42.0 vs base 30.5; four long prompts 7.0 vs base 11.5. Kernel comparisons support rounding rather than a position-dependent defect, but these samples do not establish task quality. Expand long prompts to >=10. `gref_cmp.py` requires **no more early failures than base AND median >=0.75x base** (8.625 for 11.5), not necessarily beating 11.5 outright. |
| Runtime | Working fallback is hostROCm6.4.1 plus ROCm6.3 gfx906 Tensile files. Newest checked official/community candidate is ROCm10.1; it is not yet q36-qualified. Isolated configuration succeeded, but compile/GPU acceptance remains pending. |

The stream sync remains in `src/qwen35/q36_engine.cu` before the worker's host buffer wait. `dev_hash()` supplies that sync when enabled. **Do not claim a fully isolated root cause:** another sync already follows D2H before `out_ready` publication, so the earlier explanation that publication simply preceded unfinished writes is insufficient. The pre-wait sync's necessity is experimentally established; its precise runtime mechanism and speed cost remain to be checked. Test with `HASH=` and no `STRATA_Q36_PIPE_HASH=1`; final acceptance must also exclude debug/profiling instrumentation.

There is no evidence that a new wave64 backend is needed to wire rocBLAS: `STRATA_HIP_GFX906` is the existing compatibility backend, distinct from `STRATA_ENABLE_HIP`. The gfx906 rocBLAS CMake arm is now present. That does **not** make table tuning useful: the measured dense-MMQ route bypasses `f16_inplace`, and the earlier f16/table arms were slower. Compilation, reachable execution, numerical validity and speed are separate checks. The old claim that llama.cpp cannot keep this D4 model resident on both cards is also withdrawn; the existing furnace two-card baseline already does so.

Sources: `results/benchmarks.md` section `1ba150 — Strata q36 on 2x MI50`; `~/.omp/handoffs/2026-11-15-1ba150-ornith-prefill-unlock.md`; engine `trackB-runs/step-triageP-nohash-sync.log`; source lines3540-3553; `START-HERE.md` Ornith baseline. Runtime checks: [official releases](https://rocm.docs.amd.com/en/latest/release/versions.html), [community tags](https://hub.docker.com/v2/repositories/mixa3607/rocm-gfx906/tags?page_size=5&ordering=last_updated), isolated configure log `~/code/ornith-prefill-68222e/configure-rocm10-builder.log`. No new GPU speed measurement was made for this correction.

## Historical investigation — superseded where corrected above

## Why this document exists

`ORNITH-75-FEASIBILITY.md` (2026-11-13) concluded that Ornith cannot reach 75 tok/s by making single-token decode
faster: even with routed-expert reads made free, the measured non-expert cost leaves a ceiling near 73 tok/s, and
realistic single-token decode tops out at 50–60. The vehicle for the 55–85 band is a windowed-verify engine with
grouped experts (one weight read per expert per window), which llama.cpp cannot do because its MoE path reads
experts per (token, expert) pair.

That engine already exists. This document records what it is, what state it is in, and what was done about it.

## The tree

`$HOME/Desktop/strata-tp-work/src/ornith-q36-2gpu`

- `src/qwen35/q36_engine.cu` — 5,605 lines, mtime 2026-11-14 23:19.
- `scratch-build/strata` — 42,579,584 bytes, HIP-linked against ROCm 6.4.1, **0 missing shared libraries**
  (verified with `ldd`).
- Binary strings include `qwen35moe`, `IQ2_S`, `IQ3_XXS` and `check_architecture_qwen35moe`, i.e. the build knows
  this architecture and these expert quant types.
- `ACCEPTANCE.txt` (2026-11-12) records:
  - (a) DESIGN.md arithmetic tables present — PASS
  - (b) ROCm 6.4.1 HIP gfx906 build — PASS
  - (c) 37 CPU placement/budget/slot/parser assertions + 8 unit tests — PASS
  - (d) real executable, CPU-only, against an installed GGUF — PASS (plan output reproduced)
  - (e) serving command **PREPARED, NOT EXECUTED**, with the line:
    "**GPU correctness, numerical parity, actual VRAM residency and throughput: NOT TESTED.**"

That last line is missing-piece #1 in the feasibility study's table, and everything downstream (graphs under
layer split, a 3072-wide draft head, pipelined windows) is gated behind it.

## It accepts the model we actually serve

The shipped serve config `strata-ornith-122b-2gpu.json` points at
`$MNT/ai-active/LocalAI/models/ornith122b-iq3xxs-b/Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf`, whose directory
**no longer exists** — only `ornith122b-ad-d4` and `ornith-dflash` remain under `$MNT/ai-active/LocalAI/models/`.

So the engine was planned against the real D4 file, CPU-only, with `--plan-only`. It is accepted with **no pack
file**, all experts resident, MTP on:

```
strata --model $MNT/ai-active/LocalAI/models/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf \
       --gpu 0,1 --layer-split 25 --max-context <CTX> --chunk 512 --mtp 1 --plan-only
```

| ctx | card0 total | card0 margin | card1 total | card1 margin | experts/slots |
|---|---:|---:|---:|---:|---|
| 65536 | 25.36 GB | **8.19 GB** | 26.56 GB | **7.00 GB** | 256/256 both |
| 131072 | 26.05 GB | 7.30 GB | 27.58 GB | 5.97 GB | 256/256 both |
| 262144 | 27.68 GB | 4.34 GB | 29.47 GB | 2.74 GB | 256/256 both |

Card capacity is 34,359,738,368 B (32 GiB) each. `CPU expert fallback=disabled` in every plan, i.e. the engine
intends every expert to live in VRAM — the thing llama.cpp cannot do with 41 GiB of experts on 64 GiB of cards
without spilling.

KV is fp16 in these plans. MTP=1 puts the NextN block on card1.

## What was prepared

- **`strata-ornith-d4-2gpu.json`** — a D4 serving config derived from the shipped one: D4 model path, ctx 262144,
  `--mtp 1`, `--expert-slots 0`, `--layer-split 25`, `--vram-reserve 0.75,0.75`, `--no-graph`. All referenced
  paths verified to exist (model, engine, tokenizer).
- **`$HOME/local-ai/run/ornith-q36-gpu-validate.sh`** — the first GPU run. It waits for the Flint
  single-card baseline (`20261115T0310Z-37e5de-flint-singlecard-ref`) to leave `running`, requires 60 s of GPU
  quiet and an acquirable `run/gpu.lock`, then runs the engine at **ctx 4096** and captures residency, placement
  and error lines. Small context deliberately: the question for run #1 is "does it load, place all experts and
  emit tokens", not throughput.

## Honest risk statement

The study rates GPU correctness of this copy as a **high unknown**: it has never executed on a GPU for this model,
and the native MMVQ Q4_K path at N=3072 plus IQ2_S expert blobs are unexercised here. Expected failure modes are a
crash, a silent misplacement, or incoherent output. Nothing in this document should be read as evidence that it
works — only that it is built, planned, and now armed to be tried.

## What success would and would not prove

- **Success (loads, all experts resident, coherent tokens)** proves the engine is a viable vehicle and unblocks the
  remaining work: token parity vs llama.cpp on a fixed prompt, then a decode measurement against the 46–48 t/s
  baseline.
- **It would not by itself produce 55–85 t/s.** That band needs graphs under layer split (150–300 LOC), a
  3072-wide draft head (50–100 LOC) and pipelined windows (1,000–1,500 LOC), in that order of risk.

## Reproduce

```
cd $HOME/Desktop/strata-tp-work/src/ornith-q36-2gpu
scratch-build/strata --model $MNT/ai-active/LocalAI/models/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf \
  --gpu 0,1 --layer-split 25 --max-context 262144 --chunk 512 --mtp 1 --plan-only
```

CPU-only; no GPU is touched by `--plan-only`.

---

# RESULT — first GPU run, 2026-11-15 01:10-01:14Z

Executed `run/ornith-q36-gpu-validate.sh` after 37e5de freed the cards. Exit **134 (SIGABRT)**. The failure is
environmental, not architectural.

## What worked — this is the important half

```
strata-q36 placement: card0 PCI=<pci-45> free_before=34321989632
strata-q36 placement: card1 PCI=<pci-48> free_before=34321989632
strata-q36: 899 tensors (layout checked), 4.14 GiB on the GPU in 10.9 s
strata-q36: prompt experts on the native grouped kernels
strata-q36: context 4096 cells, prompt chunk 512, MTP block loaded, 29.45 GiB of VRAM free
strata-q36 residency: card0 layers=[0,25) expert_bytes=20777984000 slots=256/256 every_layer
                      device_used=23538434048 free=10804527104 CPU_experts=0
strata-q36 residency: card1 layers=[25,48) expert_bytes=20474703872 slots=256/256 every_layer
                      device_used=24607981568 free=9734979584 CPU_experts=0
strata-q36 residency: pinned-host handoff active; graphs=per-stage sessions=1 MMQ=off; GPU correctness unverified
```

So on real hardware: the D4 GGUF loads with its layout checked, **all 256 routed experts are resident on both
cards with `CPU_experts=0`**, the MTP block loads, the native grouped expert kernels are selected, per-stage
graphs are on, and placement lands on the expected PCI addresses `<pci-45>` / `<pci-48>`. That is exactly the
capability llama.cpp cannot provide on this model. VRAM after placement: 23.5 GB used / 10.8 GB free on card0,
24.6 GB used / 9.7 GB free on card1.

## What failed

```
rocBLAS error: Cannot read /opt/rocm-6.4.1/lib/rocblas/library/TensileLibrary.dat:
  No such file or directory for GPU arch : gfx906
```

ROCm 6.4.1's rocBLAS ships Tensile libraries for gfx908, gfx90a, gfx942, gfx1030, gfx1100-1102, gfx1200-1201 —
**no gfx906**. MI50 support was dropped in ROCm 6. The generic `TensileLibrary.dat` fallback is also absent, so
rocBLAS cannot service any GEMM on this card.

The engine's *own* rocBLAS path is opt-in and off (`create_rocblas_state` returns null unless
`STRATA_ROCBLAS_TUNING` is set). The failing call arrives through the prefill GEMM layer, which uses
`hipblasSgemm` / `hipBLASLt`, and hipBLAS descends into rocBLAS. `STRATA_DENSE_MMQ=1` was tried and did take
effect (`prefill gemm: dense MMQ on`) but a remaining call site still reaches hipBLAS, so it aborted identically.

llama.cpp survives the same gap because it links rocBLAS but does not route these ops through it — it has no
hipBLAS/hipBLASLt dependency at all.

## Options to unblock

1. **Provide a gfx906 Tensile library.** A ROCm 5.x rocBLAS ships one. This is a system-level change (installing
   or side-loading an older rocBLAS, or pointing `ROCBLAS_TENSILE_LIBPATH` at a gfx906 table) and needs explicit
   approval before anything is installed.
2. **Route the remaining GEMM to the engine's own MMQ kernels.** The engine already has `STRATA_DENSE_MMQ` and a
   full MMQ path; this is a code change to find and gate the last hipBLAS call site. No system change.
3. **Build without hipBLAS/hipBLASLt.** `CMakeLists.txt` does `find_package(hipblas REQUIRED)` and links
   `roc::hipblaslt` / `roc::rocblas` unconditionally, so this needs a source edit plus a rebuild.

Option 2 is the least invasive and keeps the box unchanged. Option 1 is fastest if an approved ROCm 5.x rocBLAS
is acceptable.

## What this run did and did not establish

- **Established:** the engine loads this model, places every expert in VRAM on both cards, and reaches the first
  compute call. The residency/placement half of the feasibility study's missing piece #1 is now measured, not
  projected.
- **Not established:** token correctness, numerical parity, or throughput. The run aborted before producing a
  single token.

## Side-load attempt 1 — ROCm 5.7 Tensile table: loads, then SIGSEGV

Per the plan to avoid any system change: extracted `rocblas 3.1.0.50700` (ROCm 5.7.0) with `dpkg-deb -x` into
`$MNT/ai-test/rocm57-tensile`, copied its 156 gfx906 files (142 MB) to `~/gfx906-tensile`, and ran the engine with
`ROCBLAS_TENSILE_LIBPATH=~/gfx906-tensile`. `/opt/rocm-6.4.1` and `build-iq` were not touched.

Result: **exit 139 (SIGSEGV)**, versus 134 (SIGABRT) before. The failure mode changed, so the table was found and
loaded — but rocBLAS 4.4.0 (ROCm 6.4.1) crashed on Tensile kernels built by rocBLAS 3.1.0. That is a major-version
format gap, and it is the expected outcome rather than a surprise.

Residency was again perfect before the crash: 256/256 experts on both cards, `CPU_experts=0`, card0 23.5 GB used /
10.8 GB free, card1 24.6 GB used / 9.7 GB free, MTP block loaded, native grouped kernels.

**Next attempt: a closer-versioned table.** ROCm 6.3 ships `rocblas 4.3.0.60300` — one minor version from the
installed 4.4.0, versus a major version for 5.7. If 6.3 still carries gfx906 kernels, the format should match and
the side-load has a real chance. This is being checked before any code change.

## Historical runtime constraint — withdrawn

The earlier instruction to stay onROCm6.4.1 because newer releases could not help was unsupported. Official support status does not exclude community gfx906 libraries; isolated newer runtimes need not replace the working host installation. Current policy requires testing the newest candidate while retaining rollback. The old binary's sonames prevent drop-in loading underROCm10.1 (HIP major7, rocBLAS major5, hipBLAS major3); rebuild separately rather than inventing compatibility symlinks.

## BREAKTHROUGH — the engine runs on GPU (2026-11-15 01:24Z)

**The fix was the Tensile table version, not the ROCm version.** ROCm 5.7's table (rocBLAS 3.1.0) segfaulted —
a major-format gap. ROCm 6.3's table (rocBLAS **4.3.0**) works against the installed 4.4.0: one minor version apart.

```
ROCBLAS_TENSILE_LIBPATH=$HOME/gfx906-tensile-63   # 156 gfx906 files from rocblas 4.3.0.60300
strata-q36: warmed up in 2.6 s (one prompt chunk, a decode step, a speculative step)
```

`/opt/rocm-6.4.1` untouched, `build-iq` untouched, nothing installed. The 6.3 package was extracted with
`dpkg-deb -x` into `$MNT/ai-test/rocm63-tensile`; only its `*gfx906*` files (142 MB) were copied out.

### First measurements

| arm | prefill | decode |
|---|---:|---:|
| q36 two-card, no MTP, ctx 4096 | 154.2 tok/s (32 tok in 207.5 ms) | **44.0 tok/s** (128 tok in 2911.0 ms) |
| q36 two-card, MTP | — | **refused**: `unsupported option with --layer-split: --spec` |
| llama.cpp furnace, f16 KV (baseline) | ~570 tok/s | 46.2-46.7 tok/s |

Tokens were produced and are coherent-looking ID streams; correctness/parity against llama.cpp is **not yet checked**.

### What this means, honestly

- **The engine is real and runs.** Missing piece #1 in the feasibility study — "GPU correctness, numerical parity,
  actual VRAM residency and throughput: NOT TESTED" — is now half-answered: it loads, places all 256 experts per
  card with `CPU_experts=0`, and generates.
- **It is not yet faster.** 44.0 vs ~46.5 tok/s decode, and 154 vs ~570 tok/s prefill. On this first run it is
  slower than llama.cpp on both axes.
- **The architectural lever is still locked.** `--spec` (the MTP verify window) is *unsupported under layer split*,
  which is precisely the study's missing pieces #2 (graphs under layer split) and #3 (pipelining). Without a verify
  window there is no "one expert read per window" and therefore no path to the 55-85 band. The 44.0 figure is a
  single-token decode with all experts resident — the same shape as llama.cpp, minus llama.cpp's tuning.
- **Prefill is the bigger gap** (154 vs 570 tok/s, 3.7x). Worth understanding before any decode work, since it
  suggests the dense/GEMM path is not yet competitive.

### Next steps, in order

1. Token parity: same prompt through both engines, compare logits/tokens. Without this the 44.0 number is a
   throughput curiosity, not a result.
2. Understand the prefill gap (154 vs 570).
3. Get `--spec` working under layer split (missing piece #2/#3) — that is the only route to the 55-85 band.

### Reproduce

```
bash run/ornith-q36-measure-1ba150.sh     # both arms; needs ~2 min and the GPU lock
```

## Lever sweep — nothing moves it (2026-11-15 ~01:45Z)

`run/ornith-q36-sweep-1ba150.sh`, 7 arms, `--bench-pp 512 --bench-tg 128`, ctx 8192, 3 reps each, exit 0 on all.
All arms used the side-loaded ROCm 6.3 Tensile table.

| arm | prefill pp512 | decode tg128 |
|---|---:|---:|
| **base** | **232.7-233.4** | **42.5-42.6** |
| chunk1024 | 232.4-232.5 | 42.4-42.5 |
| pf_mmq (`STRATA_PREFILL_MMQ=1`) | 232.4-232.6 | 40.5-42.5 |
| pf_f16 (`STRATA_HIP_PROMPT_F16=1`) | 232.0-232.6 | 40.8-42.5 |
| mtp1 | 226.0-226.2 | 41.2-42.5 |
| mtp2 | 218.0-225.7 | 42.4-42.5 |
| mtp1_pf_f16 | 225.5-226.0 | 42.2-42.6 |

**Base is the best arm on both axes.** MTP is neutral-to-negative at batch 1 (as the architecture predicts without a
verify window). The prefill knobs are neutral on prefill and cost 2-5% on decode. Chunking is neutral.

## Historical rejected assessment: rebuilding cannot fix it

The hypothesis was that a tuned GEMM table would close the prefill gap (232 vs llama.cpp's ~570). It cannot:

```
STRATA_ROCBLAS_AVAILABLE    compiled in: 0     (build.ninja)
STRATA_HIPBLASLT_AVAILABLE  compiled in: 0     (build.ninja)
hipBLASLt gfx906 kernels:                 0     (ships gfx908/90a/942/1100/1101/1200/1201 only)
tune_hipblaslt target:                    not in this build
tune_rocblas target:                      not in this build
```

The two "rocBLAS" strings in the binary are help text, not a code path. So prompt GEMMs run on **plain hipBLAS**,
and there is no configuration that changes that:

- **hipBLASLt is a dead end on this card** — AMD ships zero gfx906 kernels for it. Enabling it would be a no-op.
- **rocBLAS tuning is a dead end** — the path is not compiled in, the tuner is not a build target, and it would be
  tuning a rocBLAS that has no gfx906 kernels of its own (we feed it side-loaded 4.3.0 ones).

That is why every prefill knob landed at ~232: they all route into the same untuned hipBLAS.

**llama.cpp is faster because it has hand-written gfx906 kernels (MMQ), not because of a flag or a table.** That is
kernel development, not a rebuild.

## Historical verdict — withdrawn by current assessment

The engine tops out at **42.5 decode / 232 prefill** on this box against llama.cpp's **46.5 / 570**. It is slower on
both axes and no available configuration closes the gap.

The only remaining decode lever is the verify window (`--spec`), which throws under layer split
(`q36_engine.cu:5316`) and needs 150-300 LOC. Pipelining exists but its own source documents wrong tokens (diverges
at position 0, 19.6 t/s).

**Recommendation: stop.** The durable value from this work is (a) the engine demonstrably loads and places all 256
experts per card on GPU, and (b) the version-matched gfx906 Tensile side-load is a reusable fix for any gfx906 BLAS
work on ROCm 6.4.1. Chasing the last few t/s is not worth days of kernel work on a model llama.cpp already serves
faster.

## CORRECTION (2026-11-15, later): the BLAS paths CAN be integrated — my earlier conclusion was wrong

The earlier answer “no, not on this card” was wrong; the existing gfx906 backend can integrate rocBLAS.

**Superseded.** An earlier version of this section claimed the BLAS paths were unreachable on gfx906. That was
wrong, and the error is worth recording so nobody repeats it.

`STRATA_HIP_GFX906` is a **separate backend** from `STRATA_ENABLE_HIP` (`CMakeLists.txt:86`), and this build has it
**ON**:

```
STRATA_HIP_GFX906:BOOL=ON
STRATA_BUILD_QWEN35_GFX906:BOOL=ON
STRATA_ENABLE_CUDA:BOOL=ON
STRATA_ENABLE_HIP:BOOL=OFF
```

`CMakeLists.txt:84-85` states it directly: *"separate from STRATA_ENABLE_HIP (the wave32 RDNA backend): with it on,
STRATA_ENABLE_CUDA is on and STRATA_ENABLE_HIP stays off, so every 'CUDA' branch of the tree is the one taken."*

So the BLAS gates at `:831`/`:838` are unreachable **because they test the wrong variable**, not because gfx906 is
unsupported. The fix is small: add an `elseif(STRATA_HIP_GFX906 AND STRATA_ROCBLAS_AVAILABLE)` arm that links
`roc::rocblas` and defines `STRATA_ROCBLAS_AVAILABLE=1` on `strata_prefill`.

Verified: `find_package(rocblas CONFIG QUIET)` and `find_package(hipblaslt CONFIG QUIET)` both **succeed** with
`CMAKE_PREFIX_PATH=/opt/rocm-6.4.1` (`roc::rocblas FOUND`, `roc::hipblaslt FOUND`). `rocblas_DIR` is absent from
this build's cache, which confirms the `find_package` call never ran in the gfx906 branch — consistent with the
patch being needed.

### 1. The wave32-only rule still applies — but to the other backend

A native-HIP configure fails at `cmake/hip_backend.cmake:31`:

```
Strata HIP supports wave32 gfx1100, gfx1101, gfx1200 and gfx1201
(unvalidated: gfx1010;gfx1011;gfx1012;gfx1102;gfx1103;gfx1030;gfx1031;gfx1032;gfx1034;gfx1150;gfx1151;gfx1152)
CMAKE_HIP_ARCHITECTURES is 'gfx906'
```

gfx906 is **wave64** and is not in the validated, community or unvalidated lists. So the configuration this engine
has been running on MI50 — `STRATA_ENABLE_HIP=OFF`, `STRATA_ENABLE_CUDA=ON` — is not a misconfiguration; it is the
only configuration that builds for this card, through the CUDA-compatibility shim.

### 2. Both BLAS paths are gated on HIP mode

`CMakeLists.txt:831` and `:838` read `if(STRATA_ENABLE_HIP AND STRATA_<X>_AVAILABLE)`. With HIP off, those blocks
are unreachable regardless of whether the CMake packages are found. The packages *are* present
(`/opt/rocm-6.4.1/lib/cmake/rocblas`, `.../hipblaslt`) — that was never the blocker.

### 3. Even if forced, the vendor libraries cannot serve gfx906

- **hipBLASLt ships 0 gfx906 kernels** (gfx908/90a/942/1100/1101/1200/1201 only). Enabling it would compile and
  then fail or fall back at runtime.
- **rocBLAS 6.4.1 ships 0 gfx906 Tensile kernels.** It only works here because of the side-loaded ROCm 6.3 table
  (`ROCBLAS_TENSILE_LIBPATH`), which is a runtime workaround, not a build integration.

### Current integration correction

No new wave64 backend is required for this integration: the existing `STRATA_HIP_GFX906` compatibility backend is the correct branch. The gfx906 rocBLAS arm has been added. The prior232/42.5 measurement was a baseline, not a physical ceiling, and a table speedup from another model was only a hypothesis. Later measurements above establish split-MMQ gains and a promising but not yet performance-validated pipeline fix. Vendor hipBLASLt gfx906 assets were absent in the inspected older runtime; this is not proof that every future/community implementation is impossible.

## Approved next decode work — 2026-11-15, 68222e

The user requested execution after compaction, by the main agent only, of all three opportunities below. Preserve the correctness and ~500tok/s prefill goals; no silent quality reduction, extra power or GitHub publication.

1. **Fused MoE output + MTP3:** existing `benchC.tsv` has C1(MTP1)=58.1 versus C5(MTP1+`STRATA_Q36_MOE_OUT_4K=1`)=60.8 (+4.6%) on repetitive output. C8 combines fusion with MTP3 in `benchC.sh`, but no saved C8 rows exist. Measure against MTP3 alone on real prompts; do not assume additive speedup.
2. **Expert decode kernels:** first profile current q36, then optimize its dominant IQ expert path. Historical furnace profile had9.17ms experts within23.9ms wall. Holding other costs fixed,1.5x expert speed gives47.98tok/s (+14.7%);2x gives51.77 (+23.7%). These are calculations on the old profile, not current q36 predictions. Keep a bitwise/numerical and functional regression against the selected baseline.
3. **Cheaper speculative verification:** measure tokens accepted per cycle and total draft+verify cost for MTP0/1/2/3 on actual coding prompts. Optimize the measured dominant repeated work; expert reuse is not automatically faster. Recheck output parity and rollback/state reuse. Existing llama.cpp MTP-depth run averaged47.95no-spec/48.64MTP (+1.4%); it does not establish current q36 behavior.

Public evidence: [same-chip Strata PR5361](https://github.com/Niko1221/Strata/pull/5361) reports95->125tok/s on FOUR MI50s and a DIFFERENT model; not a transferable31.6% forecast. [Expert bytes/kernel bandwidth preprint](https://arxiv.org/html/2610.34440) finds deduplication can lose until5–8rows ornever. [Sparse-MoE overlap preprint](https://arxiv.org/html/2610.38981v1) finds significant routing reuse on H100/B200, not MI50. Read primary sources; research logQ1914–Q1916 records the public queries and limitations.

Reject shortcuts already measured:200W gave+0.9% no-MTP/-1.3% MTP; `--draft-vocab` is inactive with this Q6_K head; existing decode pipeline C4=56.2 was below C1=58.1. Stage graphs already exist. The old57–85tok/s feasibility range is assumption-driven, not a validated limit or promise.
