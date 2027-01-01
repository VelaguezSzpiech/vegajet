# The Flint setup on workstation — complete reference (session b66928, 2026-11-15)

**What Flint is:** "Flint Preview" — a 49-layer MoE (arch `flint`, llama.cpp-family
engine), n_embd 2048, 32 heads / 4 KV heads (GQA), 256 experts with 6 active per
token, vocab 150144, **native context 262144**. Served from a custom gfx906
(llama.cpp fork) engine built specifically for the MI50 (Vega 20).

**Status:** integrated into OMP via the model router, smoke-checked in a real OMP
session (runs `20261115T1344Z` main PASS, `20261115T1348Z` dflash-dual PASS).
Operational quickstart lives in `results/flint-v3-omp-integration-b66928.md`;
this document is the full engine/custom-work reference.

---

## 1. Component map

| Component | Path | Identity |
|---|---|---|
| Engine release (v3, current) | `~/local-ai/mi50-native-engine/releases/20261115T124800Z-gfx906-v3-1199074` | base upstream commit `e574a17b…`, package sha `25c1a114…`; `llama-server` sha256 `1cea25ee4c9a71d3da60334a8f2318e5450f21396b35fbd6294d091872ec88b5` |
| Engine release (v2, rollback) | `…/releases/20261115T111658Z-gfx906-optimized-706619` | qualified 59.04–59.21 t/s, exact-output parity |
| Runtime (bundled, per release) | `<release>/runtime/{lib,rocblas/library}` | matching HIP/rocBLAS assets; `ROCBLAS_TENSILE_LIBPATH` points here |
| Kit (launcher + tools) | `<release>/kit/` | `flint.sh` (profiles), `tools/run_flint.sh` (preflight+serve), `tools/{bench.py,compare.py,prepare_dflash.py,test_*}` |
| Model | `$MNT/h/ai-runtime-work-59afbb/flint-models/flint-UD-Q4_K_XL.gguf` | 25,054,688,704 B, sha256 `63c2ecc4…6e072f`, UD-Q4_K_XL quant |
| DFlash drafter (own-head) | `…/flint-dflash2-draft-q8_0-ownhead.gguf` | 1,086,893,888 B, sha256 `090fa8e505514b9a4be89086edac33f1445c2f401cd3d1ffcf4045d0bfb1fc11` + `.manifest.json` (5 draft layers @ targets 6/16/27/37/47, block 8, own head, exact target-head copy verified) |
| Permanent launcher | `~/local-ai/run/flint-v3-campaign-37e5de/flint-v3-best.sh` | pins the winning env, calls kit `flint.sh optimized` |
| systemd unit | `~/.config/systemd/user/flint-server.service` | CTX=262144, port 8016, self-acquiring GPU lease |
| Router route | `$MNT/coding/projects/omp-local-router/router.py` → `flint: ('flint-server.service', 8016, 262144)` | backup `router.py.bak-b66928-flint` |
| OMP registry | `~/.omp/agent/models.yml` → provider `flint`, model `flint/flint` | ctx 262144, reasoning false, maxTokens 32768; backups `models.yml.bak-flint-*` |
| Campaign ledger | `~/local-ai/run/flint-v3-campaign-37e5de/ledger.json` | stage states + evidence |

## 1b. Engine lineage and provenance

| Generation | Release / source | What it was |
|---|---|---|
| v0 (research) | upstream llama.cpp 80088fa + e574a17 builds; xxDoman v5 container control | established the MI50 baseline: single-card ~57.5–58.6 t/s, stack-version-neutral, layer/tensor split rejected |
| TP-AMAX (59afbb→37e5de) | run 20261115T1030Z-37e5de-flint-tp-native-qual | external native engine with the correct Flint tensor-split (distributed amax reduction) — qualified: dual-tp parity exact 43.96 t/s (host-staged collective), dual-layer 57.2 ≈ single; ngram lookup rejected |
| v2 (qualified production) | `20261115T111658Z-gfx906-optimized-706619` | furnace-techniques port (GCN repack + DPP) measured; REPACK=0 wins 59.04–59.21 t/s; rollback target |
| v3 (current) | `20261115T124800Z-gfx906-v3-1199074` | the custom gfx906 kernel package (this release): MMVQ/grouped/amax/q8-cache kernels + DFlash kit + head-only + small-collectives. Package: `~/Downloads/flint-mi50-native-engine-37e5de.zip` (239 MB), source manifest sha `58925591…`, 4188 source files, 15 changed/added; base upstream commit `e574a17b…`; builder image sha `0ad63d7b…`; validation.json: hip_full_build PASS (6 targets, CPU-only claims honest), server version PASS, CPU checks PASS |

The v3 package's own validation was CPU-only by its own admission — every GPU
qualification here (173/173 operator suite, replay, the OMP checks) is ours.

## 2. How serving works, end to end

1. OMP sends a request with model `flint` to the router (`127.0.0.1:8099`).
2. Router checks safety (TRIPPED/NO-GPU-STOP latches, guard services, heartbeat,
   both 150 W caps), stops any other engine's unit, proves `run/gpu.lock` free,
   starts `flint-server.service`, and verifies identity (`/v1/models` id `flint`,
   reported n_ctx ≥ 262144, status loaded).
3. The unit runs `flint-v3-best.sh` → kit `flint.sh optimized` →
   `tools/run_flint.sh`, which re-checks the latches/guards/heartbeat/150 W caps/
   both cards idle, verifies the model sha256, exports the release runtime, and
   execs `llama-server`:
   `-m flint-UD-Q4_K_XL.gguf -ngl 99 -sm none -c 262144 -np 1 -fa on --jinja
   --reasoning off --alias flint --temp 1.0 --top-p 0.95 --top-k 20 -b 2048
   -ub 512 -t 12 -ctk f16 -ctv f16 --host 127.0.0.1 --port 8016 -lv 4
   --spec-type none`
4. **Trap (hit twice, never again):** `run_flint.sh` acquires `run/gpu.lock`
   ITSELF. Never wrap it in an external flock — the inner `flock -n` refuses and
   the server dies instantly (failed runs 20261115T1338Z/1343Z).
5. Kit `flint.sh` profiles: `single` | `optimized` | `head-only` | `dual-layer`
   | `dual-tp` | `dflash-single` | `dflash-dual` (+ `-lookup` variants).
   `optimized`/`head-only`/`dflash-*` default the four v3 flags to 1; we pin
   them explicitly anyway.

## 3. The custom engine work (what makes this fork special)

Delivered as `flint-mi50-engine-v3.zip` (source release; v2→v3 delta applied and
verified; built via the package's own `apply-and-build.sh` into the release
above). Base: llama.cpp at commit `e574a17b…`. The v3 delta touches 15 files:

**New custom gfx906 kernels (the performance work):**
- `ggml/src/ggml-cuda/mmvq-gfx906.cuh` — `mul_mat_vec_q_gfx906` and
  `..._grouped` HIP kernels: single-sample MMVQ for Q8_0/Q5_K/IQ4_XS with
  routed-expert (`mul_mat_id`), broadcast, fused-GLU (SWIGLU/GEGLU/
  SWIGLU_OAI/SWIGLU_CLAMP) and bias paths; `mmvq_gfx906_dispatch/launch/load_q8`
  host-side dispatch. Gated by `ggml_cuda_should_use_gfx906_mmvq()` =
  env `GGML_CUDA_GFX906_MMVQ=1` AND cc==VEGA20 AND shape in the supported
  plan (`mmvq-gfx906-plan.h`; k∈{512,1024,2048,4096}, tail rows, expert planes).
- `ggml/src/ggml-cuda/flint-gfx906.cuh` — `flint_amax_q8_1` fused amax kernel
  (gated by `GGML_CUDA_FLINT_AMAX_FUSE`).
- `ggml/src/ggml-cuda/mmvq-gfx906-plan.h` — shape support tables.
- **Grouped shared-expert kernel** — `mul_mat_vec_q_gfx906_grouped` +
  `ggml_cuda_should_use_gfx906_grouped()` (env
  `GGML_CUDA_GFX906_GROUPED=1`): handles the MoE shared expert together with
  routed experts in one launch.

**Modified core (v2→v3):**
- `mmvq.cu` — gfx906 dispatch hook ahead of the stock MMVQ path; per-graph
  **Q8_1 activation cache** (`ggml_cuda_q8_1_cache_acquire`, env
  `GGML_CUDA_Q8_1_CACHE=1`, ≤1 MiB entries, alias-invalidated within a graph);
  relaxed MMVQ batch assert when gfx906 dispatch applies; fusion-args extended
  (shared_type/shared_rows/shared_stride_row_x).
- `ggml-cuda.cu` — AMAX fusion plumbing + dispatch counters; shared-expert
  match for grouped fusion.
- `common.cuh` — q8_1 cache entry struct + context fields.
- `allreduce.cu/.cuh` — host-staged allreduce options: FP32 MAX
  (`GGML_CUDA_AR_MAX=1`), SUM block counts
  (`GGML_CUDA_AR_SMALL_BLOCKS`∈{1,2,4,8}), bf16 wire threshold
  (`GGML_CUDA_AR_BF16_THRESHOLD`; we keep 0 = FP32-exact).
- `ggml-backend-meta.cpp`, `llama-model.cpp/.h` — flint arch registration.
- `tests/test-backend-ops.cpp` — `test_gfx906_mmvq` (138 cases) and
  `test_gfx906_grouped` (12 cases) operator suites; `tests/CMakeLists.txt`;
  `tests/test-gfx906-mmvq-host.cpp` host-side shape checks.
- DFlash speculative decoding lives in `src/models/dflash.cpp` /
  `dflash2.cpp` (+ `lilicorr.cpp`): `--spec-type draft-dflash2` with
  `--spec-draft-n-max 3|7` (block 4/8), `--spec-draft-p-min 0`,
  `--spec-draft-sampling greedy|probabilistic`, own-head support
  (`--require-own-head` in prepare_dflash.py, `DRAFT_REQUIRE_OWN_HEAD=1`).

**Kernel design details (from the package README, author-documented):**
- MMVQ gfx906: Q8_0/Q5_K/IQ4_XS for K=512/1024/2048/4096, T=1/2/4/8, routed
  experts + speculative verification; short rows use 16/32/64-lane groups; Q8
  consumes complete blocks with bounded tail load. Accumulation order changes —
  bitwise-identical logits are NOT promised (relevant to any future parity gate).
- Grouped fusion: one launch for K=2048/T=1, six 512-row routed + one 1024-row
  shared output; routed/shared branches may differ in type; flattened grid of
  2048 wave64 CTAs over 4096 output rows.
- AMAX fusion: fuses the ten-operation F32 AMAX chain (width 512/1024), exact
  aliasing supported, ≤48 rows also produce Q8_1 for the next matvec; larger
  prefills omit the extra quantized copy.
- Q8 reuse: ≤2 buffers ≤1 MiB, gfx906/stream-0/legacy-alloc only, clears between
  graph evaluations; capture records producers/consumers.
- Small collectives: mapped host staging + HIP system-scope release/acquire
  (no P2P needed), contiguous F32 ≤64 KiB including the 24-byte decode AMAX;
  MAX preserves pool1d seed/operand order, never narrows to BF16; SUM wire 1/2/4/8
  blocks (default 8); unsupported inputs fall back BEFORE mutation.
- Head-only: mirrors trunk+KV on both cards, partitions vocab rows; full trunk
  must fit EACH card; no P2P; duplicates transformer work (head-only lever,
  deferred).
- DFlash: full SHA256/arch/tokenizer/layer-tap verification before launch;
  own-head derivative = draft's own norms/encodings + exact target
  embedding/output tensors (manifest-verified).

**Qualification evidence (reused, not re-run):** operator suite flags-ON
**173/173 PASS** (MMVQ 138, AMAX 17, GROUPED 12, REUSE 6) vs CPU reference;
replay fixture PASS graphs on+off (caveat: `hipGraphLaunch` not independently
observed); flags-off GROUPED/AMAX/REUSE PASS. Build: exit 0, ldd clean,
CPU checks all pass (`build.log`: "all 2 test(s) passed").

## 4. Every flag/setting in the winning configuration

| Flag / setting | Value | Meaning | Why |
|---|---|---|---|
| `GGML_CUDA_GFX906_MMVQ` | **1** | custom gfx906 MMVQ kernels (routed/fused/tail-row) | the decode lever; flags-ON path is the qualified one |
| `GGML_CUDA_GFX906_GROUPED` | **1** | grouped shared+routed expert kernel | independent of MMVQ; 12/12 PASS |
| `GGML_CUDA_Q8_1_CACHE` | **1** | per-graph q8_1 activation cache | prefill lever; REUSE 6/6 PASS |
| `GGML_CUDA_FLINT_AMAX_FUSE` | **1** | fused amax kernels | AMAX 17/17 PASS |
| `GGML_CUDA_REPACK` | **0** | weight repacking | measured ~1.6 t/s SLOWER + 25 s first-prompt spike (v2 campaign) |
| `GGML_CUDA_AR_BF16_THRESHOLD` | **0** | bf16 allreduce wire | FP32-exact collectives; bf16 loses precision |
| `GGML_CUDA_AR_MAX` | 0 (unset) | FP32 MAX allreduce | dual-tp branch, deferred |
| `GGML_CUDA_AR_SMALL_BLOCKS` | 8 (default) | SUM block count | dual-tp branch, deferred |
| `GGML_CUDA_PEER_ALLREDUCE` / `GGML_CUDA_P2P` | unset | peer/P2P paths | X399 has no P2P (capability=0, firmware-gated; branch stopped per policy) |
| `MI50_TENSILE_LIBPATH` | **unset** | tuned Tensile | `~/gfx906-tensile-63` REJECTED: SIGSEGV on 2nd-prompt prefill; bundled release assets only |
| `HSA_OVERRIDE_GFX_VERSION` | 9.0.6 | gfx906 identity | kit-set |
| Server args | `-c 262144 -fa on -b 2048 -ub 512 -t 12 -ctk/-ctv f16 --temp 1.0 --top-p 0.95 --top-k 20 --reasoning off` | full ctx, flash-attn, f16 KV | kit defaults; OMP registry mirrors reasoning:false |
| Placement | single card (DEVICES=0, `-sm none`) | one MI50 | v2 campaign: single ≈ dual for Flint; dflash-dual is the 2-card option |

**Known defect — never run this release with the four kernel flags off:** the
stock MMVQ fallback returns wrong results for q8_0/q5_K tail-row shapes
(`rows=17,tokens=1,routed=1`, fused and unfused; 11 failing rows,
nondeterministic NaN/ERR≈1.0 = uninitialized read). The flags-ON gfx906 dispatch
passes the exact same shapes (0 failed rows). Diagnosis (supersedes the earlier
"glu=2 crash" misread — the suite completed; it was failing rows, not a crash):
`.omp/diagnoses/v3-mmvq-flagsoff-glu2-crash.md`. Deferred, not fixed: excluded by
configuration.

## 5. Measured performance (real OMP, engine-log diagnostics)

Main config (single card), occupied context ~13.4–13.7K tokens:
- Cold prefill (8,941-token first prompt): **883 t/s** (10.1 s)
- Warm prefill (182–325 new tokens on cached 13.4K): 465–617 t/s
- Decode (62–3,087-token turns): **78.7–83.5 t/s** (~12.0–12.7 ms/token)
- OMP whole-task wall (incl. tools): task1 45.6 s, task2 58.6 s

dflash-dual (target ROCm0 + draft ROCm1, own-head drafter, N_MAX=3, greedy):
- Cold prefill: 858 t/s; warm 440–516 t/s
- Decode: **98.8–111.6 t/s** (~9.0–10.1 ms/token)
- Draft acceptance 0.55–0.72 per request, mean accepted length 2.87,
  per-position 0.78/0.61/0.48; placement verified from the memory breakdown
  (target 24.7 GB on ROCm0, draft 1.1 GB on ROCm1)

**Labeling:** single-session diagnostics, not a qualified A/B — no repeats, no v2
arm under this campaign, no occupied-long-context (32K+) measurement. The v2
reference (59.04–59.21 t/s, same GGUF/ctx/sampler, `results/flint-v2-qualification-37e5de/REPORT.md`)
suggests the v3 flags-on stack is a real decode gain, but that comparison was
not re-run here — a lead, not a measurement.

**Full context:** configured at 262144 everywhere (unit, router, registry); not
yet load-verified. KV at 32K = 983 MiB → ~7.9 GiB at full ctx on top of ~23.6 GiB
weights → ~0.9 GiB headroom on one 32 GiB card. If the first start OOMs, fall
back to CTX=131072 (unit env) + ROUTES context 131072 (both must match; the
router compares backend n_ctx against ROUTES). Commands in
`results/flint-v3-omp-integration-b66928.md` §4.

## 5b. The full lever history — everything that was tried (v1 → v3)

Measured on this box, identical GGUF (flint-UD-Q4_K_XL sha 63c2ecc4…, 150 W, guards,
temp 0 / 500-token decode unless noted):

| # | Lever | Result | Verdict |
|---|---|---|---|
| 1 | Stack: xxDoman v5 control (b12128 + patched rocBLAS 5.2.0, ROCm 7.2.1) | 56.5–57.5 short / 52.8–53.6 @23.3K | v1 baseline (run 20261115T0310Z-37e5de-flint-singlecard-ref) |
| 2 | Stack: newest upstream llama.cpp e574a17 (ROCm 10.1 builder libs) | 57.9–58.6 / 53.2–53.8 | statistically equal to v5 control — decode not stack-version-limited |
| 3 | Layer split (both cards) | 57.05–57.45 / ~51.5 @23.3K | REJECTED for decode: per-layer PCIe handoff costs 1.5–4% at depth, zero short gain; second card = VRAM headroom only |
| 4 | Tensor split (dual-tp, TP-AMAX patch) | 43.96 t/s (parity exact) | REJECTED: 23% slower — host-staged generic collective; X399 has no P2P (hipDeviceCanAccessPeer=0 both directions, kernel/firmware gate; branch STOPPED per user instruction) |
| 5 | ngram lookup speculation | 55.72 t/s, acceptance 3/493 | REJECTED for prose |
| 6 | Q5_K_XL quant (single card, 8K ceiling) | 58.8–59.5 short | +1–2% vs Q4 at short ctx, equal at 5.8K — quality alternative only (8K ctx limit) |
| 7 | PolyStrata gfx906 engine port | build fails 79/149 (q36 cuBLAS-symbol errors) | NOT FEASIBLE WITHOUT KERNEL PORTING (time-boxed out; run/flint-59afbb/polystrata-feasibility.md) |
| 8 | Furnace-techniques port into TP-AMAX engine (GCN weight repack + DPP warp reductions), run 20261115T1225Z | repack ON 58.26 vs OFF 57.45 (+1.4%); dual-layer+repack 56.70; dual-tp+repack 42.19 | The furnace +24% dense-model gain does NOT transfer to Flint MoE Q4 decode (expert matvecs already near HBM roofline). DPP = small win inside noise |
| 9 | v2 engine REPACK=0 (final v2 config) | **59.04–59.21** | v2 BEST (+1.5% vs v1 best) — repack costs ~1.6 t/s on this MoE + 25 s first-prompt scratch spike (run 20261115T1255Z-37e5de-flint-v2-repack-ab) |
| 10 | Tuned Tensile `~/gfx906-tensile-63` | 58.92 first prompt, then SIGSEGV on 2nd prompt prefill | REJECTED: ROCm 6.3-era lib incompatible with the runtime's rocBLAS generation |
| 11 | bf16 allreduce wire (`GGML_CUDA_AR_BF16_THRESHOLD` >0) | precision loss | REJECTED: FP32-exact (threshold=0) retained |
| 12 | v3 custom gfx906 kernels (all four flags ON) | decode 78.7–83.5 t/s in real OMP at ~13.7K ctx (vs v2's 59.04–59.21 reference at 32K/short-ctx benchmark) | **ADOPTED — the big decode lever** (uncontrolled comparison: different workload; controlled A/B not run) |
| 13 | dflash-dual speculation (own-head drafter, N_MAX=3) | decode 98.8–111.6 t/s in real OMP; acceptance 0.55–0.72, mean len 2.87 | PASSED its one smoke check; costs the 2nd GPU; N_MAX=7 untested |

**Why single card wins for Flint:** the 25 GB Q4 model fits one 32 GiB MI50 with
room for 32K ctx; MoE expert matvecs are HBM-bandwidth-bound, so splitting adds
PCIe handoffs (layer) or host-staged collectives (tensor) with no bandwidth relief.
The second card pays off only as the DFlash draft host.

## 5c. Research history (what the community knew)

Research log block Q1900–Q1908+ (2026-11-14/15, sessions 59afbb/37e5de):
- **No public MI50 Flint benchmark existed** (Q1900–Q1907 all DEAD/LEAD). Closest
  external anchors: author-reported MI60 32GB 61–63 t/s (UD-Q4_K_XL, 32K allocated
  not populated, llama 9ae73e6, Mixa image); RTX3090 stock 139.8 / patched 161.4;
  RX7800XT Vulkan ~49; RTX8060 SHIP 56.9→61.5. None establishes MI50 numbers.
- **Flint upstream merged 2026-10-21** (a37cc461), depending on the adaptive
  expert-activation amax PR (threshold 1024) and a chat-template hex-escape PR.
  Author-reported 10–30% autoscaling slowdown noted, not local.
- **Upstream explicitly DENIES Flint tensor-split** at 80088fa
  (`src/llama-arch.cpp:1432–1473`, graph 2566–2572): activation amax cannot be
  split. The v3 TP-AMAX engine implements the correct distributed reduction —
  that is exactly what the TP-AMAX patch was.
- **Community decode figures are NOT local predictions** (R4). Our v1/v2 numbers
  (57.5–59.2 single card) matched the MI60 anchor band (61–63) after adjusting
  for hardware.

Model research (Q-block, 59afbb): config 49 layers (14 full / 35 sliding, window
513), hidden 2048, 32 Q / 4 KV heads (128-dim), 256 experts / top-6 sigmoid
normalized, two leading dense layers, shared FF 1024, routed FF 512, dense FF
6144, multiple EOS, untied embeddings; sliding-window attention explains the
small decode decay at depth (-5% at 23.3K actual).

## 6. Lever ranking (by evidence strength)

1. `GGML_CUDA_GFX906_MMVQ=1` — custom MMVQ kernels; decode ~80 t/s at 13.7K ctx
   vs v2's ~59 reference (uncontrolled comparison).
2. dflash speculation — +20–35% decode in one sample; costs the 2nd GPU.
3. `GGML_CUDA_REPACK=0` — avoids a measured regression.
4. Bundled Tensile — avoids a measured SIGSEGV.
5. `GGML_CUDA_Q8_1_CACHE` / `GGML_CUDA_FLINT_AMAX_FUSE` — prefill-side; qualified
   correct, individual effect unmeasured (ablation deferred).

## 7. Deferred / untested (explicit, per user scope change 2026-11-15)

Flag ablations; head-only profile; dual-layer/dual-tp; MAX/SUM collectives
(probe prebuilt: `kit/tools/test_host_collectives.sh`, compiled OK); occupied
long-context; DFlash N_MAX=7, dflash-single, probabilistic sampling; speed A/B
vs v2 and vs non-speculative; repeated samples; the flags-off fallback repair.

## 8. Reproducing / rebuilding

- Rebuild from source: the release's `kit/tools/build_flint_candidate.sh` /
  package `apply-and-build.sh` (PREFIX must point at the releases PARENT — the
  script appends `releases/` itself; a trailing `releases/` creates the nested
  `releases/releases/` trap, already hit and fixed in `kit/native.env`).
- Kit tests need `MI50_CONFIG=<release>/native.env` (they re-source it with
  `set -a`, overriding exported BIN/RUNTIME).
- The minimal MMVQ repro compiled against each release lives at
  `run/flint-v3-campaign-37e5de/failures/repro_mmvq{,.cpp,_v2,_v3}` (S3 evidence,
  deferred).
- v2 rollback launcher: `run/flint-59afbb/flint-v2-best.sh` (REPACK=0,
  AR_BF16=0, tuned Tensile unset, P2P unset).

## 9. Where everything is logged

- Runs: `results/runs/20261115T1344Z-…`, `20261115T1348Z-…` (+ the two deadlock
  FAILs 1338Z/1343Z, closed with notes); narrative: `results/benchmarks.md`
- OMP session artifacts: `run/flint-v3-campaign-37e5de/omp/runs/<id>/`
  (server.log, task1/2.json, sess/*.jsonl, engine-timings.txt, summary.json)
- Diagnosis: `.omp/diagnoses/v3-mmvq-flagsoff-glu2-crash.md`
- Ledger: `run/flint-v3-campaign-37e5de/ledger.json`
- Handoff: `~/.omp/handoffs/2026-11-15-b66928-flint-v3-minimal-handover.md`
- Package: `~/Downloads/flint-mi50-native-engine-37e5de.zip` (239 MB);
  extracted `/tmp/flint-v3-37e5de/flint-mi50-engine-v3` (readme, validation,
  source-changes.diff)
