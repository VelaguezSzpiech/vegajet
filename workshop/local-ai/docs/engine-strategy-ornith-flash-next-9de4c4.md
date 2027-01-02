# Engine strategy for Ornith and Flash-Next — does a custom engine make sense? (2026-11-14, session 9de4c4)

Status: **analysis / decision input. No GPU run, no build, no source edit.** Every number is labelled:

- **MEASURED** — this machine, with the cited run or doc.
- **INFERENCE** — arithmetic from GGUF tensor sizes and measured bandwidth; not a run.
- **UNVERIFIED** — stated by a doc or a person, not reproduced here.

Question from the user: *build our own fully custom engine for Ornith and Flash-Next, like the DeepSeek
`strata-dsv41` one — can we reuse that engine, and would it give better results?*

## 0. Headline

1. **There is no separate "DeepSeek engine" to reuse.** `strata-dsv41` is one model path inside the Strata
   codebase, next to `qwen4exp` (Flash-Next) and `qwen35moe` (Ornith). The same tree already contains all
   three plus `src/split`, `src/spec`, `src/ngram`. What we have is **three engine paths in one codebase**,
   built in three different trees. The real work is **unification**, not a new engine.
2. **Flash-Next does not need a new engine.** It already runs on a purpose-built 2-card tensor-parallel
   engine at **80.81 t/s soak / 46.5 t/s real OMP decode / 628.7 t/s prefill at 190K context**, with all
   24,576 experts resident (MEASURED, `results/runs/20261114T0023Z-ce818f-flash-190k-split24-astra-final`).
   Its byte budget gives a ~141 t/s ceiling (INFERENCE), so it sits at ~57 % of roofline. The remaining
   headroom is kernel fusion/overlap, worth maybe 1.2–1.3×, not a rewrite.
3. **Ornith's problem is capacity, not engine design.** 51.7 GB of weights on a 32 GB card is why 166 of 256
   experts run on the CPU and decode sits at 16.5–17.4 t/s (MEASURED, G-MS-03). With both MI50s (68.7 GB)
   the model fits fully resident; the byte budget then allows **~99 t/s** (INFERENCE). The first move is a
   **2-card residency test with llama.cpp — zero new code** — not an engine project.
4. **A greenfield engine is not justified.** The dsv41 path is ~40 source files derived from upstream Strata
   and Project Maya (MIT). Writing that from scratch is months of work to arrive behind the kernels we
   already have.

## 1. What actually exists today

| Model | Arch (GGUF) | Engine in use | Cards | State |
|---|---|---|---|---|
| Qwen3.8-Flash-Next UD-IQ3_XXS | `qwen4exp` | `src/split` (fnx tensor split) + MTP + spec + PLE | 2 | **production**, 190K ctx, 46.5 t/s real (MEASURED) |
| Ornith-1.5-122B IQ3_XXS-B | `qwen35moe` | llama.cpp b11857, `--n-cpu-moe 22` | 1 | 16.5–17.4 t/s at 4K (MEASURED, G-MS-03) |
| Ornith-1.5-122B | `qwen35moe` | q36 (`src/qwen35`), 6 patches | 1 | **built, never run on the card** (G-EN-03) |
| DeepSeek-V4.1-Flash | `dsv41` | `strata-dsv41` | 2 | ran at 35 t/s reference (MEASURED, `dsv41-speed-findings-80346f.md`) |

Facts that decide the question:

- `src/dsv41` is DeepSeek-only by construction: CSA2 sparse attention, CED encoder/decoder split, FP4 KV,
  Engram, DSpark (`results/dsv41-engine-landscape-80346f.md` §0). **None of that transfers** to a
  `qwen35moe` or `qwen4exp` graph.
- What *does* transfer is infrastructure, and it is already shared: IQ dot4 kernels, HIP decode graph,
  expert slots/ranking, `src/split`, `src/spec`, `src/ngram` (PLE reader), PCIe ring, GGUF loader.
- In the dsv41 tree the Ornith path is **switched off on gfx906**: `CMakeLists.txt:982`
  `if(NOT STRATA_HIP_GFX906)` guards `strata_qwen35`, with the comment that q36 "calls cuBLAS entry points
  the wave64 compat layer does not map … and its kernels assume 32-lane warps".
- Those blockers are exactly the six patches already written for `~/src/strata-ornith-9986`
  (`results/ornith-strata-build-notes.md`): `cublasSgemm`/`cublasGemmStridedBatchedEx` mapping,
  `cudaStreamCreateWithPriority`, `STRATA_D_FMTS` +18/+21, `kNativeHBytes` 1024→2048, the CMake opt-in.
  So "enable the DeepSeek tree for Ornith" is **a known, small patch set — days, not months**.
- `src/split` is not a general splitter: its geometry gate (`model.cpp:1277`, `:1287`) accepts only
  `qwen35.` (Qwen3.8-**27B**, `FNX_27B`) or `qwen4exp.` (Flash-Next) and throws otherwise. **Ornith-122B has no 2-card path
  in Strata today.**

## 2. The numbers that decide it

Tensor totals read from the actual GGUF files with `gguf-py` (this session, 2026-11-14):

| | Ornith IQ3_XXS-B | Flash-Next UD-IQ3_XXS |
|---|---|---|
| Weights on disk | 51.70 GB | 54.82 GB + 28.80 GB Engram table |
| Experts | 45.75 GB (88.5 %), 256/layer, 8 used | 50.29 GB (92 %), 512/layer, 10 used |
| Dense + head read per token | 5.62 GB | 3.97 GB |
| Active experts per token | 1.43 GB | 0.98 GB |
| **Bytes per token** | **7.05 GB** | **4.95 GB** |
| Ceiling at 0.70 TB/s (INFERENCE) | **99 t/s** | **141 t/s** |
| Measured | 16.5–17.4 t/s (1 card, CPU experts) | 80.81 soak / 46.5 real (2 cards, 190K) |
| Share of roofline | 17 % | 57 % |

Consequences:

- **Ornith is dense-heavy, not expert-heavy, per token.** 80 % of the bytes each token are the 48 blocks of
  attention/linear weights, not the 8 routed experts. So an engine that only optimises expert streaming
  cannot fix Ornith; residency and dense-weight streaming can.
- **Ornith fits on 2 cards.** 51.7 GB weights + 1.63 GiB fp16 KV at 64K + ~2 GB buffers ≈ 55 GB of 68.7 GB.
  At 262K the KV grows to ~6.5 GiB and it still fits. (INFERENCE from G-MS-03 geometry and the fp32/fp16 KV
  figures in `results/ornith-perf-plan.md`.)
- **Layer split is sequential**, so 2 cards do not double bandwidth; they remove the CPU. Time per token
  becomes 7.05 GB / 0.70 TB/s ≈ 10.1 ms → 99 t/s ceiling, realistically 40–60 t/s at 40–60 % efficiency.
  That is exactly the 40–50 t/s goal, reached without a new engine.
- **Tensor split would double the ceiling (~198 t/s) but needs the kernels to be coarse** (the 22–32 µs law in
  `docs/2x-mi50-60-70-tps-plan.md` step 6). For Ornith that means one fused expert kernel per layer first;
  it is the second-stage optimisation, not the first move.

## 3. Answer to "can we reuse the DeepSeek engine"

| Piece | Reusable for Ornith? | Reusable for Flash-Next? | Note |
|---|---|---|---|
| `ds4_*` model graph (CSA2, CED, FP4 KV, Engram, DSpark) | No | No | DeepSeek architecture only |
| IQ2_XXS/IQ1_M dot4 kernels (`ds4_iq.cu`) | Partly | Partly | Ornith uses IQ3_XXS; llama.cpp's `vec_dot_iq2_xxs_q8_1` is the reference |
| Decode graph / persistent kernel (`ds4_decode_graph.hpp`) | Yes | Yes (already has pipeline windows) | The one real speed lever both could still use |
| Expert ranking / placement (`ds4_experts_rule.hpp`, `ds4_store.hpp`) | Yes | Yes (already has `--expert-profile`, `--expert-cache`) | |
| `src/split` tensor parallel | **No** — geometry gate rejects 122B | Already in use | Would need a third geometry |
| `src/spec` controller, `src/ngram` PLE reader | Yes | Already in use | |
| `ds4_pcie.cuh` ring link | Yes | Already in use (`--pcie-frac`, pipeline windows) | |

So the honest form of "reuse the DeepSeek engine" is: **one gfx906 build of the Strata tree that carries
`qwen4exp` + `qwen35moe` + `dsv41`**, sharing kernels and launcher. That is a maintenance and packaging win.
It is **not** a speed win by itself, and it does not make Ornith faster than the 2-card residency test will.

## 4. Recommended sequence (cheapest decisive test first)

**Gate 0 — free the cards.** Flash-Next production currently holds 32.1 + 31.3 GB VRAM
(MEASURED, `rocm-smi` 2026-11-14). Any Ornith test needs `flash-next.service` stopped and the user's
endpoint moved, per `run/gpu.lock` and `STATUS.md`.

**Gate 1 — Ornith on 2 cards, llama.cpp, no code (~1 GPU window).**
`-ngl 99 -ts 0.5,0.5` (or 26/26 layers), `--n-cpu-moe 0`, f16 KV, 4K prompt, then 64K. This answers the only
question that matters: *is capacity the whole story?* Expected 40–60 t/s (INFERENCE). If it lands there, the
Ornith workstream becomes tuning (MTP, KV type, prefill), not engine building. **No 2-card Ornith run exists
in `results/` today — this is the cheapest missing measurement on the machine.**

**Gate 2 — only if Gate 1 stalls below ~35 t/s: run the existing q36 build.** It has never executed on the
card (G-EN-03). One run tells us whether the q36 path is even a candidate before anyone adds 2-card support
to it. If it runs, the 2-card work is: third geometry in `src/split` or a layer-split mode in q36.

**Gate 3 — unify the gfx906 build (parallel, no GPU).** Apply the six known patches into the dsv41 tree,
enable `strata_qwen35` on gfx906, get one binary with `--families` = `qwen4exp qwen35moe` plus the
`strata-dsv41` target. Days of work; removes the three-tree drift that caused this question.

**Flash-Next — do not rebuild.** Continue the fnx tuning line: the measured spread across recent configs is
62.3 → 80.8 t/s soak (`split22` 69.8, `dflash2` 62.3, `split24` 80.8), so configuration still moves the
number more than any kernel rewrite would. The realistic remaining gain is 1.2–1.3× (INFERENCE).

## 5. Risks and constraints

- **RAM is the tight resource, not VRAM.** 62.67 GB total, 6.24 GB available, 4.88 GB swap in use while
  Flash-Next runs (MEASURED, run env). Ornith's 51.7 GB load + Flash-Next's 28.8 GB Engram table cannot
  coexist. Only one model family resident at a time.
- **Power/thermal policy is unchanged**: 100 W sustained, 150 W for ≤3 min, guard at junction 90 °C,
  edge/HBM 80 °C, shared blower on it8686 pwm4. A fully resident 122B will run the cards harder for longer
  than the current Flash-Next profile; the guard's clock rule applies to unprotected engines.
- **q36 on gfx906 is unvalidated at runtime**, and upstream says its kernels assume 32-lane warps. The
  wave64 audit found no shuffle-width defect (`results/ornith-64lane-audit.md`), but compile ≠ correct.
- **The 35 t/s DeepSeek number is a reference, not a deployment baseline** (`dsv41-speed-findings-80346f.md`);
  do not use it as evidence that a custom engine automatically beats llama.cpp on another architecture.

## 6. What would change this recommendation

- Gate 1 landing well below 35 t/s with all experts resident → the engine path is justified; start with the
  q36 runtime validation, then the split geometry.
- A second 122B-class model arriving that also needs >32 GB → the 2-card layer-split work becomes general
  infrastructure and pays for itself twice.
- Flash-Next soak dropping below ~60 t/s at 190K after tuning is exhausted → revisit kernel fusion, using
  the dsv41 decode-graph pattern as the reference implementation.

## 7. Evidence index

- `START-HERE.md` §6 (measured table), `GOLDEN.md` G-MS-03, G-EN-02, G-EN-03, G-MD-01.
- `results/ornith-perf-plan.md` (execution plan, KV geometry, q36 slot counts).
- `results/ornith-strata-build-notes.md` (the six gfx906 patches).
- `results/dsv41-engine-landscape-80346f.md` §0 (what the dsv41 architecture is and is not).
- `docs/2x-mi50-60-70-tps-plan.md` (2-card topology, tensor vs layer split).
- `results/runs/20261114T00*ce818f-*` (Flash-Next 2-card measurements).
- GGUF tensor totals computed 2026-11-14 in this session from
  `$MNT/d/LocalAI/models/ornith122b-iq3xxs-b/` and
  `$MNT/ai-active/LocalAI/models/flash-next-unsloth-ud-iq3xxs/UD-IQ3_XXS/`.
