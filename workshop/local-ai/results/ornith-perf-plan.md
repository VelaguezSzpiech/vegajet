> Latest actionable extension: [Autotuning execution plan](#autotuning-execution-plan--2026-11-09). Adapter/search are planned, not yet executed.

# Ornith on our machine — execution plan

**ACTIVE — consolidated plan, 2026-11-09, ornith-plan-1109.** This section controls the work. The earlier plan and reviews below are retained as history and technical evidence; their conflicting priorities are superseded by this section.

## What we are building

One reliable, optimized Strata setup for Ornith-1.5-122B on our **MI50 32GB, Threadripper 1920X and 64GB RAM**, at the existing **100W sustained power policy**. Aim for **40–50 generated tokens/second while working with 64K tokens of real code and conversation**, with good coding answers and reliable tool use. This is the current 64K user scope, not a claim about the model's maximum window.

Keep the current patched engine as the recovery baseline. Improve it in measured steps, then combine the winners. Work continues after the first successful load or first speed gain: find the next largest delay and address it. “Eliminate bottlenecks” means remove avoidable delays and keep moving the limiting factor; hardware will always impose some remaining limit.

## The work, in order

| Step | Plain-language purpose | Work to do | Completion evidence |
|---|---|---|---|
| 1. Make the starting point trustworthy | Know that it answers correctly and that the speed counter is honest | Fix the launcher and measurement bugs; pin the working runtime and model; verify cooling, guard and ownership; validate the existing Ornith build; record an actual 64K baseline. | Correct coding/continuation outputs, real token counts, recorded timings and a reproducible baseline. |
| 2. Stop wasting graphics memory | Keep more model work on the MI50 and less on the slower CPU | Validate and integrate the existing fp16 context-cache patch. Audit duplicate weights, temporary buffers, embedding placement and unused drafting allocations. Allocate the expert cache from actual free memory. | More useful model weights resident, no memory overrun, improved latency or headroom, preserved answers. |
| 3. Fix the long-context slowdown | Prevent a large codebase from making every new token unnecessarily expensive | Profile q36 attention at populated 64K. First improve shared-cache access ordering; then implement tiled reuse of keys/values across query heads, with bounded registers/shared memory. Reuse work across verified draft tokens only after the no-draft path is correct. | Lower attention time at 64K; attention parity, retrieval and multi-turn state checks pass. |
| 4. Make CPU and GPU cooperate | Avoid leaving the MI50 idle while the CPU handles missing experts | Activate our existing packed-expert, pinned-memory and CPU/GPU split implementation. Use a representative coding profile. Tune split fraction, cache size and CPU threads independently, accounting for RAM and transfer contention. | Lower total token time, verified split actually active, no swapping, stable held-out workloads. |
| 5. Find the best model representation | Reduce expensive offloaded work without quietly degrading Ornith | Finish the missing small-quant kernel/loader support from public patch 0003. Compare current zephel01 with verified AtomicChat candidates; consider the exact Unsloth reproduction file only if informative. Test CPU unpack cost as well as file size. | A quality/speed comparison on our tasks. Keep the original as quality control; reject gains that fail the quality contract. |
| 6. Optimize the remaining hot code | Spend effort where most time is actually going | If expert arithmetic dominates, tune existing kernels, repack layouts and fuse operations. If transfers dominate, improve cache admission and bounded prefetch. If synchronization dominates, redesign dependencies/waits. If dispatch is material, test graphs and fusion. Optimize prompt processing separately. | A repeated end-to-end gain for each retained change, backed by a trace showing which delay shrank. |
| 7. Add acceleration that pays for itself | Generate multiple verified tokens per expensive model pass where useful | Test MTP off/1/2 after the earlier work; check recurrent-state rollback and sampling. Test prompt lookup separately for editing existing files. Investigate the newly found DFlash2 lead only if drafting remains a justified next opportunity. | Faster emitted-token throughput including rejected drafts, correct output distribution/greedy behavior as applicable, no long-context regression. |
| 8. Finish the usable setup and repeat | Turn individual wins into a stable coding system | Combine winning patches, repeat acceptance runs, exercise tool calls and multi-turn code editing, record reproducible configs and rollback. Re-profile the combined build and pursue the next justified improvement. | A working launch profile with measured speed/quality, sustained stability, and a documented remaining bottleneck. |

Steps 2–5 interact: freed memory changes expert residency; smaller experts change transfer and CPU costs. Measure each independently, then retune split/cache on the combined candidate. Do not assume their speedups multiply.

## First implementation batch

1. **Repair measurement and configuration:** `scripts/ornith-arm-strata.sh` must use the requested CPU thread count (currently writes 12), never substitute character count for token count, and support explicit model/config selection. Verify actual loaded context, explicit MTP-off behavior and split activation. Pin image digest and record binary/model hashes. Capture every config with bench_record.
2. **Validate base:** use the existing saved correctness references only if complete and valid. Existing gate requires nontruncated answers, first divergence at least 32 tokens and teacher-forced top-1 agreement at least 90%. Add expert-format numerical parity and multi-token scratch-bound checks. If no adequate trusted reference exists, resolve that prerequisite before publishing speed. No new llama speed tests.
3. **Baseline:** current quant, MTP off, engine-auto slots, populated 64K, repeated cold and follow-up turns. Record CPU expert work, GPU attention/expert/dense work, transfers, cache misses and critical-path waits. Instrumentation runs are separate from clean timing runs.
4. **Memory candidate:** base plus existing P1 fp16-KV patch only. Expected allocation saving at exactly 65,536 positions is **1.625 GiB including MTP cache geometry** (calculation, not measured speedup). Measure whether that actually reduces offloaded work.
5. **Split candidate:** verify split binary with split disabled, then enable the full pack/profile/pinned-RAM contract. Start cache at 512MB, compare 1024/2048MB only when justified. Compare CPU threads 4/6/8/12 and fixed fractions 0.25/0.5/0.75, then adaptive balancing. Screen one dimension at a time at 64K; confirm winners against interleaved controls.
6. **Long-context kernel candidate:** implement P2 only after the attention trace establishes its cost. Integrate with the winning memory/split configuration after separate correctness and timing gates.
7. **Quant candidate:** inspect exact GGUF tensor types; port the missing IQ1/IQ2 pieces, not just a permissive whitelist. Gate each format using actual rows. Test each quant independently, then repeat the best scheduling settings. No automatic downgrade of quality to satisfy the speed headline.

## How all existing findings affect this plan

| Evidence | What we use it for | What we do not conclude |
|---|---|---|
| GOLDEN G-EN-03 and the b65633 handoff: three existing Ornith builds compile | Reuse base, split and fp16 work instead of restarting the engine port | Compilation proves neither correctness nor speed |
| `ornith-64lane-audit.md`: corrected audit found no shuffle-width defect | Preserve the valid logical-32-lane approach | Do not rewrite all kernels merely because MI50 uses wave64 |
| Q523–Q528, Q800/Q801: public AMD split/cache recipe reaches 39–41 t/s short context but falls at 4K | Port the missing quant support and activate real CPU/GPU overlap | Not a 64K MI50 prediction |
| Q802 / upstream issue #2464: q36 context-related attention slowdown | Make full-context attention a primary engineering task | More expert cache alone cannot be assumed to solve it |
| Q410/Q411: smaller quant candidates already investigated/downloaded | Check existing files first, then test quality and residency on our workload | Cross-publisher quality scores are not directly comparable |
| Local d476e7 runs: dot4 already used, measured launch floor, waits and storage screens | Inspect q36's actual instruction use and waits; avoid a blind “enable dot4” project and blanket filesystem changes | These runs use Flash-Next Coder, not Ornith; percentages and rankings do not transfer |
| a74857 hardware probes and roofline work | Use transfer/bandwidth measurements as dated hardware constraints, rechecking only where the candidate depends on them | Flash-Next depth laws and multi-card projections are not Ornith ceilings |
| Q801: Ornith MTP and helper GPU regressions in another setup | Make drafting and helper work conditional on net measured benefit | More drafts/cards do not guarantee more speed |
| Thermal incidents and 100W retakes | Keep sustained safety policy; verify junction and guard records | Do not treat more power as a shortcut or reuse noncompliant measurements |
| Q802: newer DFlash2 mention contradicts old “no drafter exists” research | Keep a bounded follow-up lead if earlier changes leave drafting promising | A named drafter is not verified gfx906 support |

Sources: `results/benchmarks.md` (d476e7 runs from 20261109T1351Z through 20261109T145xZ as individually listed there), `results/roofline-2card-model-2026-11-09.md`, `results/research-log-mi50.md` Q400–Q414/Q500–Q539/Q800–Q803, `results/ornith-strata-build-notes.md`, and `results/ornith-64lane-audit.md`. Preserve the raw run identities and caveats when using any number.

## Quality and acceptance

Create a fixed held-out coding set covering bug fixes, refactoring, structured tool calls and retrieval from distant parts of the supplied code. Run available project tests on generated changes in an isolated workspace. Keep calibration/profile prompts separate from these tasks. For a quant change, report task pass counts and regressions against the current quant; do not accept a speed improvement by hiding failed tasks.

At each meaningful candidate: three or more repeated 64K runs, cold and follow-up separated, enough generated tokens for stable timing (target 512 or more), unique realistic context, same prompts/config except the intended change, no guard trip. Compare clean wall-clock emitted-token throughput; report median and range, prefill time, time to first token and memory usage. More requests in parallel are not a substitute for single-user speed. Close every run with a verdict and update the benchmark narrative.

The acceptance target is 40–50 t/s at 64K, with maintained coding quality and stable longer multi-turn use. If the target is reached, check remaining practical headroom instead of stopping at the first passing sample. If it is missed, report exactly where the remaining **20–25 ms/token budget** is spent and which next change can reduce it. No physical-ceiling claim without supporting measurements.

## Optional hardware use and operational prerequisites

The RTX 3070 is a later, bounded experiment if a measured portion of work can run there with a net benefit after transfers and display-memory reservation. Verify its driver first; mixed HIP/CUDA support is an engineering prerequisite. Do not base the primary plan on a second MI50 purchase, firmware changes, overclocking, disk formatting or relaxed power limits. Those remain action-specific approvals, not assumed steps.

Before GPU work, obtain ownership through STATUS, verify no stop/trip latch, guard heartbeat, fans, 100W cap and model markers. Current session checks could not establish all live services; another session holds the GPU. This does not block writing/building the plan but blocks claiming readiness to run.

Each implementation batch ends with a recoverable candidate, exact commands/configs, a measured verdict and an updated next action. The immediate next action is **measurement-launcher repair and base correctness**, followed by the first 64K trace—not another broad engine survey.

---

## Historical plan and supporting reviews (superseded where conflicting)

# Strata q36 perf work — plan and verified geometry (2026-11-09)

Tree: `~/src/strata-ornith-perf` (branched from the gated `strata-ornith-9986` at `f96dd5ef…`, so the gate target is
untouched). Builds are CPU-only.

## Verified geometry (from the GGUF, not from documentation)

| Property | Value | Consequence |
|---|---|---|
| `attention.head_count` | **32** | 32 query heads per layer |
| `attention.head_count_kv` | **2** | 2 KV heads |
| **G = 32 / 2** | **16** | **16 query heads share each KV head** — every K/V cell is re-read 16× per token |
| `key_length` / `value_length` | 256 / 256 | HD = 256 |
| attention layers | 12 + the MTP block = **13** | KV cost per position |
| KV bytes/pos/layer | 2 heads × 256 × 4 B × 2 (K and V) = **4 096 B** | × 13 = **53 248 B/pos** |
| KV at 64K / 256K | **3.5 GB** / 14.0 GB | fp32; q36 has no `--kv` |

The `kvh = h / (H / HKV)` line in `k_attn_part` is that 16:1 ratio written in code, so P2 is founded on the model's
own header rather than on an assumption.

## P1 — fp16 KV (implemented, compiling)

Storage only: `kc`/`vc` become `__half*` (`dalloc_t<__half>`), `k_attn_prep` writes `__float2half`, `k_attn_part`
reads `__half2float`, `k_kv_f16` becomes a plain copy, and the two KV size estimates change `×4 → ×2`.
Expected: **−7 GB at 256K, −1.75 GB at 64K**, plus half the attention K/V traffic. Unmeasured.
Gate: the normal gate rule (fp16 storage is not bit-identical), plus a 128K needle check when depth work resumes.

## P2 — reuse the KV across the 16 query heads of a group (design)

Current `k_attn_part` launch: `dim3(nc, nt * H)` with `blockIdx.x = chunk` and `blockIdx.y = (t, h)`. Each block
streams its chunk's K/V for `kvh = h / 16`, so **16 blocks re-stream the identical cells** — the redundancy is
textbook and, at 64K, it is 16 × 3.5 GB of reads per token if nothing is cached.

Two changes, in increasing effort:

1. **Reorder only** (small): make `blockIdx.x` index the *head within a group* and `blockIdx.y` the chunk, so the
   16 heads that share K/V run adjacently and hit the same L2 lines back to back. Cheap, safe, measurable on its own.
2. **Fuse the group** (medium): one block per (chunk, kvh) loads the chunk's K and V into shared memory once
   (one 256-float slice at a time, `kChunkCells` cells) and computes all 16 query heads from it. Removes the
   re-read entirely at L2 as well as at DRAM; needs LDS budget work because `qs[HD]` becomes 16 × 256 floats.

## P3 — expert-kernel variants behind existing env vars (GPU arm, config only)

Sweep what the engine already exposes: `native_gu_amd` (em 1/2/4), `native_gu_lds` (em 5-8), `native_gu_fused`,
`STRATA_EXPDEC=1` with R/MINB/DR/RB (`iq_kernels.cu:6374-6415`, `:4060-4096`), at 64K, R2 decode, keep the best and
confirm at depth. No code change, so it can run before P1/P2 are gated.

## P4 — HIP graphs in hybrid mode (deferred)

`use_graph = false` for hybrid (`:2895`). Only worth restoring **if** experts still spill after P1; skipped.

## Order

Gate → P3 sweep (GPU) while P1/P2 build → P1 gate + arms → P2 → P4 only if justified by P1's numbers.

## Review — 2026-11-09, ornith-plan-1109: implementation plan for 40–50 t/s

Status: ACTIVE planning review; no new GPU measurement. This section supersedes the execution order above where it conflicts with the 2026-11-09 Strata-only and 64K-only decisions. Preserve the earlier sections as design history. The earlier phrase “branched from the gated” is incorrect: the base build is **ungated** (G-EN-03 and b65633 handoff).

### Target and acceptance

Run Ornith-1.5-122B on the installed MI50 32 GiB, Threadripper 1920X and 62.7 GiB RAM. Treat “our GPU” as this MI50; the RTX 3070 is an optional later engineering experiment, not assumed usable. “Full context” here means the standing **64K populated unique context** decision, not the model's maximum supported window. Allocate output headroom separately and report actual prompt tokens. Target single-user autoregressive decode **40 t/s minimum, 50 t/s stretch** on real coding follow-up turns; report cold prefill, TTFT and cold decode separately. Do not count aggregate multi-user throughput or rejected draft tokens.

Acceptance: at least three repeated 64K runs with 512+ emitted tokens per follow-up, plus correctness/long-context retrieval and coding checks, no guard trips, sustained 100 W policy, and captured memory/temperature telemetry. Report median and range, not only the fastest sample. A short-context result cannot satisfy this target. Quant changes are separate quality/performance choices, not silent replacements.

### What already exists and what to reuse

- Base `~/src/strata-ornith-9986`, commit `4280e6f`, binary `f96dd5ef…`: compile and dependency checks passed; runtime correctness remains unproven. Reuse the format dispatch entries, CPU scratch/FF sizing fixes, hipBLAS and stream aliases, and opt-in qwen35 build option. Do not redo the port from scratch.
- Split `~/src/strata-ornith-split-git`, `9fb41eff`, binary `19d451c4…`: pack/profile/pinned RAM tier and CPU/GPU split already ported; not measured. This is CPU/GPU expert splitting, **not** two-GPU tensor parallelism.
- P1 `~/src/strata-ornith-perf`, `826c13f`, binary `bfb3664e…`: fp16 KV already compiles. Gate it before combining it with split.
- Reuse Q500–Q509 and Q520–Q528 for compatibility and patch provenance; Q510–Q519 plus the corrected `ornith-64lane-audit.md` for wave64. The audit found no shuffle-width defect: no speculative blanket wave64 rewrite.
- Q529–Q539 cover alternative engines, AVX2 and drafting; Q410–Q411 cover smaller quants. Their external results are leads, not MI50 forecasts. The external 7900 XTX Ornith split result does not establish 40 t/s on Vega 20. Flash-Next results are a different engine/workload.
- Existing historical Ornith llama result is 16.5–17.4 t/s at 4K, not a 64K Strata baseline. Do not compute a claimed speedup against it. Reuse reference artifacts for correctness where valid; no new llama speed runs.

### Ordered implementation and decision gates

| Stage | Concrete work | Evidence that permits the next step |
|---|---|---|
| 0. Reproducible launch | Pin container digest and binary SHA; check library ABI against the actual build (the old q36 binaries link ROCm 7 libraries, so do not assume the newer 6.4.4 workstream image is interchangeable). Record both GGUF shard hashes and markers. Fix launcher units, explicit model/config selection, context headroom, MTP state and split variable passthrough. Use engine auto slots initially. | No missing libraries; exact intended model/binary/config captured; healthy guard and fan, free GPU ownership, safe memory budget. |
| 1. Correctness | Run base q36 against saved trusted f16 reference using the existing prefix ≥32 / teacher-forced top-1 ≥0.90 gate, valid nontruncated samples. First check the saved reference actually satisfies that contract. Add independent CPU numerical parity for IQ3_XXS/Q4_K expert operations and multi-token CPU FF scratch bounds; test prefill, recurrent state and continuation. Do not use undersized `STRATA_Q36_VERIFY` buffers. | A passing reference gate plus kernel/parity evidence. If saved reference is inadequate, generate a trusted reference through a separately agreed correctness path; self-consistency alone is insufficient. |
| 2. Baseline and instrumentation | Record base Strata at populated 64K, MTP explicitly off, fixed quant, auto slots and repeated cold/follow-up turns. Instrument per-layer CPU expert time, GPU dense/attention/expert time, H2D bytes, cache hits, waits, overlap and wall time. | A matched baseline run id and measured critical path. No broad tuning before this identifies the limiting stage. |
| 3. Memory first | Gate existing fp16-KV branch against base; repeat 64K retrieval and continuation. Merge into a dedicated candidate only after passing. Test optional omission of MTP weights when drafting is disabled, auditing every MTP pointer/allocation and model loading path. | Measured VRAM saved, slot count and CPU miss reduction; correct outputs. Conditional MTP loading is new work, not an existing feature. |
| 4. Hybrid expert scheduling | Gate split binary with splitting disabled (exact agreement with base). Build verified pack after per-mount space check, record profile, enable pinned RAM tier and require the `split: N RAM-tier experts pinned` log. Sweep a small fixed set of split fractions and cache sizes with fixed quant/context; tune CPU thread count separately. | Lower end-to-end decode time, correct split-check/teacher-forced outputs, bounded RSS and no swap-thrashing. Pinned memory and VRAM cache reduce other budgets; include them explicitly. |
| 5. Remove the measured bottleneck | If attention dominates: P2 head scheduling first, then tiled shared-KV attention with bounded LDS/register use. If expert work dominates: P3 native kernel variants and grouped expert fusion. If host synchronization dominates: event/dependency redesign and only then hybrid graph capture with stable buffers and dynamic-route handling. | One-variable matched A/B improvement that survives repeats and parity checks. GPU wait time is not automatically removable compute time. |
| 6. Speculation | MTP off/1/2 with acceptance, draft/verify time, rollback correctness and emitted-token throughput recorded. Then prompt lookup on real editing workloads as a separate arm. | Positive net wall-time improvement including rejected drafts; unchanged quality contract. Do not assume a 1.4× multiplier. |
| 7. Quant tradeoff | Inspect every tensor type in the verified AtomicChat files; add dispatch only where implementation and parity exist. Compare each quant separately to its own baseline and run coding/retrieval quality checks. | Demonstrated quality acceptable for the workload plus lower CPU miss cost. Publisher KL figures from different harnesses are not local quality measurements. |
| 8. Integration | Combine only independently winning changes; rerun the entire acceptance suite and realistic multi-turn coding workload. Preserve base launcher/config for rollback. | 40–50 emitted t/s demonstrated at populated 64K, or an honest measured gap and next limiting component. |

### Feasibility and time budget (inference, not a forecast)

40–50 t/s allows **25–20 ms per emitted token**. At 100 W we have no admissible Ornith Strata baseline yet, so neither target is promised. Model latency as nonoverlapped work plus the critical path through overlapping CPU expert compute, transfers and GPU compute; do not simply add concurrent profiler durations.

The verified geometry gives 53,248 B/position for fp32 KV including MTP: at 65,536 positions this is **3.25 GiB**, falling to **1.625 GiB** with fp16. These are allocation estimates, not measured HBM traffic. Sixteen query heads share each KV head; cache effects mean the earlier “16× reads” is an upper-bound algorithmic concern, not measured DRAM traffic. Profile before claiming a bandwidth gain.

Experts alone are approximately 42.2 GiB for the present quant, already larger than the MI50. Dense weights, KV and workspace further reduce residency. Therefore the strongest current-hardware path is **fp16 KV → more resident experts → correct hybrid overlap/cache → kernel tuning → profitable drafting**. Smaller quants may improve residency but retain an explicit quality tradeoff. Measure miss bytes per emitted token: any unhidden PCIe traffic must fit inside the 20–25 ms budget at measured transfer bandwidth. Measure CPU service time on Zen1 rather than importing AVX512/AMX claims.

Recent bottleneck-table findings in STATUS (wait kernel share, launch floor and dot4 use) describe another recorded workstream. Inspect its raw run/model identifiers before borrowing them; they justify instrumenting q36, not predicting Ornith speed. Do not add the claimed percentages as independent speedups.

### Deferred branches and stop conditions

Do not make the 3070 a prerequisite: live NVIDIA driver verification failed in this session. Mixed CUDA/HIP execution needs an explicit transfer/ownership design and correctness tests; no existing q36 multi-vendor support is assumed. A second MI50 could address capacity, but is purchase-gated and neither layer splitting nor tensor parallelism guarantees the target. Stay on existing hardware until profiling identifies a concrete limit that software work cannot currently remove.

No fresh external survey was needed for this plan: the existing research and local patched sources already identify the first falsifiable steps. Reopen searches only for a named missing fix or changed upstream release, including MI60/Radeon VII/Pro VII/Vega II evidence.

Session preflight: golden_check reported four failed live checks (NVIDIA driver, guard service, power-cap service status, fan service status); the cap register read 100 W. These failures do not prove service state outside this execution environment, but prevent asserting safe readiness. STATUS still assigns the GPU to d476e7. No GPU run, service modification, source patch, purchase or download was performed. Next action is stage 0 and the correctness gate after ownership and live safety are verified.

## Review — 2026-11-09, ornith-plan-1109: fresh search changes the priorities

User explicitly requested fresh queries and reproducible results. Queries and source reads are recorded as Q800–Q803 in research-log-mi50.md, including failed fetches. This supersedes the earlier decision that no fresh external survey was needed.

The nearest reproducible AMD result is lapadatbogdan's public five-patch q36 recipe, **not** a stock Strata install. Its short-context headline does not survive even 4K intact; see Q800/Q801. Thus the 64K plan needs two separate improvements: hybrid expert service time AND long-context attention. The public q36 context regression in issue #2464 makes P1/P2 central, not optional finishing work.

Concrete candidate setup (proposed, NOT tested):

- Preserve current base as correctness control. Start a candidate from the existing split port; integrate the already-built fp16 KV change separately, then grouped-head KV reuse after profiling. Keep fp32 accumulation and test attention output across context positions and multi-token verification.
- Inspect and port public patch **0003**, including IQ1_S and IQ2 dispatch/loader paths, before claiming Unsloth UD-IQ2_XXS or AtomicChat IQ2 support. Our existing split down whitelist lacks IQ2 types 16/17/22. Existing Q526 gives provenance; public patch URL is in Q803. Use per-format CPU/GPU parity on actual GGUF rows before loading the whole model.
- Prefer the already-verified downloaded AtomicChat candidate for an initial independent quant arm once its tensor types pass; use the exact Unsloth file only as a distinct reproduction candidate with verified download and enough disk for its pack. Do not assume identical file sizes mean interchangeable formats or profiles.
- Retain packed experts, pinned bounce copies and a representative coding profile, with separate held-out prompts. Set `STRATA_Q36_SPLIT=1`, initially **512 MB** split cache, and `STRATA_Q36_DTIME=1`; compare fixed split fractions 0.25/0.5/0.75 against adaptive balancing as separate arms. Choose RAM-tier size from measured available memory, not the current hardcoded 50GB default. Keep all performance trials at populated 64K/100W.
- Sweep CPU threads 4/6/8/12 separately. Current arm script prints T but writes 12 into JSON: fix this before sweeping. Also remove character-count-as-token fallback, demand server/tokenizer counts, capture actual prompt depth, fix model selection, and preserve every effective config in bench_record. These are correctness requirements for measurement, not optimization gains.
- Establish MTP-off results first. Lookup is an editing-only candidate. MTP and helper GPUs have published regressions for 122B (Q801); do not multiply an assumed speculative gain into forecasts.

Decision: keep our q36 port, complete the missing quant support, combine separately-gated hybrid splitting and fp16/grouped attention. Do not switch wholesale to PolyStrata/MoMoE; their useful results and code are references, and no gfx906/122B/64K target result was found in these searches. The oMLX community report reaches 50.8 t/s at 64K on M5 Max/128GB with MTP and no expert offload (Q802); it shows the target has an external result, but supplies no transferable Strata/MI50 speed guarantee.

Deliverables before the first performance claim: corrected measurement launcher; per-format parity evidence; base and candidate binary hashes; exact model/profile/pack identities; matched 64K runs with attention/CPU/transfer breakdown; held-out coding correctness; then a decision based on the remaining milliseconds/token. No GPU experiment or engine patch was performed during this search turn.

Validation limitation: research audit rejects the unused Q636–Q799 ranges because its hardcoded reserved-block list ends at Q599, despite STATUS reserving those ranges to other sessions and Q800–Q899 to this session. Preserve query ids and peer ownership; do not invent placeholder research or weaken the validator. Live golden-check failures remain separately recorded.


## Review — 2026-11-09, ornith-loop-1109: implementation batch and access blocker

User requested Luna and Sol execution with repeated bottleneck diagnosis, targeted research, implementation and retesting. Sol repaired `scripts/ornith-arm-strata.sh`; Luna repaired `scripts/compare_tokens.py`. Root added `scripts/ornith_trace_window.py` to analyze explicitly bounded trace windows without treating overlapping kernel sums as critical-path time. Tests and run IDs are recorded in `results/benchmarks.md` under this session. These are measurement/correctness infrastructure changes, not measured inference gains.

The old comparison was generated-prefix similarity (sometimes characters), not teacher-forced agreement. The new gate requires actual emitted IDs and candidate teacher-forced predictions in `tokens.json`, with explicit nontruncated finish metadata. `results/prompts/GATE.md` is marked superseded. Existing saved artifacts are insufficient; do not declare base correctness. The q36 direct CLI already exposes `--tokens`, `--force` and `gen:` output (`src/qwen35/q36_engine.cu:3906–3969` in the base source). It generates `forced.size()+1` predictions and its fixed-count loop does not stop on EOS: a future capture adapter must align reference inputs/predictions and establish actual EOS termination rather than inventing finish metadata.

Live preflight: cap register reads 100 W, but the execution sandbox has no `/dev/kfd` or render devices, systemd bus access returns Operation not permitted, sudo reports no-new-privileges, and NVIDIA cannot communicate with its driver. These observations establish an access blocker, not broken host services. GPU ownership stays free; no GPU load, service change or runtime performance test occurred. Full access must be selected by the user if permitted by host policy; then repeat safety and runtime verification. Source trees outside the writable workspace were preserved.

Next: verify restored device/service access, inspect immutable runtime ABI, capture a trustworthy correctness bundle through the existing direct token/force interface, validate base, then record the first populated 64K trace. Use host DTIME and GPU tracing together; wait kernels and overlapping durations cannot by themselves identify removable latency. No 40–50 t/s claim or physical-ceiling claim is supported yet. Handoff retained here because `~/.omp/handoffs` is outside the writable roots. No open jobs.


## Review — 2026-11-09 15:21Z, ornith-loop-1109: access restored and first GPU correctness

The access blocker in the preceding review is superseded: full host execution is available, golden_check passes, user released GPU and this session owns it at100W. Candidate IQ support and verifier scratch fixes are built in an isolated worktree; primitive CPU/GPU tests pass, C1 semantic correctness passes. See `results/benchmarks.md` session15:21Z for exact runs and limitations. Full independent model agreement remains unresolved. Explicit mapped pack removes the observed anonymous-allocation startup stall; populated65536-token DTIME diagnostic is now running as user unit `ornith-packed-64k`, recorded run20261109T1521Z-ornith-loop-1109-packed-64k. No speed gain claimed. fp16 KV and cgroup policy patches remain unapplied proposals. Original golden binaries preserved.


## Review — 2026-11-09, ornith-loop-1109: user-supplied Coder settings applied to Ornith scope

The supplied Flash-Next/Coder checklist is a source of candidates, not permission to silently substitute a pruned Coder model for Ornith. Existing Strata-only/64K decisions remain. Source audit by Sol on current q36 candidate:

| Checklist lever | Ornith disposition |
|---|---|
| gfx906 HIP/native build | Already built and primitive-tested; runtime uses pinned ROCm7.2 image with matching libraries. Do not swap to6.4.4 merely to reproduce another engine's environment. |
| Native expert pack / full residency | Pack active; only90/256 experts/layer fit currently. Pruned Coder residency is a different model/quality tradeoff. |
| Speculative decoding | q36 accepts `--mtp 0..7`; test1/2 after MTP0, report acceptance/walltime. `--spec`, `--mtp-q4` are not equivalent q36 flags. |
| `STRATA_HIP_PROMPT_F16` | q36 already supplies FP16inputs/FP32output to nativeGEMM; does not call generic prompt_f16/set_f16_io. Existing flag is a no-op for this path. A new output-rounding integration needs its own correctness test. |
| Prefill | Existing PACK_STREAM, then BORROW_STAGING separately (Q525); current PACK disables streaming. Compare actual65536 prompt/chunk progress before waiting through a slow full prefill. |
| KVint8/resident-window | Unsupported q36 switches; current cachefloat. Proposed P1fp16 patch is real implementation work, not a CLI toggle; clone-copy defect corrected in proposal and CPU geometry tested. |
| More expert slots | Supported auto/explicit slots or expert VRAM budget. NoMTPload (with MTP0) and host embeddings each free memory; test separately, not together. |
| CPU workers | `--cpu-threads`/`--pool-workers` equivalent q36 setting; host participates in addition to workers. Sweep4/6/8/12 only when CPU limit is measured. 15workers was not proven optimal here. |
| PLE/ngram table and shard links | Flash-Next architecture/storage-specific; not an Ornith placement setting. Do not create unrelated symlinks. |
| Runtime/harness | Host wrapper live; exact tokenizer counts and full native timing retained. OMP model/provider integration follows a stable tested Ornith endpoint. |
| Power/quality | Keep100W guard/fan and fullmodel; no tail pruning or lossy substitutions. Cap neutrality on Coder does not prove neutrality on Ornith. |

The table's ratio45.7/26.9 is1.70, not1.86; FINDINGS'1.86 uses50.1/26.9 and describes a two-card comparison. These are not current one-card Ornith measurements. Avoid categorical n4optimal claims: Coder n3/n4 are close and no nativeIQ MTPoff control exists. q36 MTPoff exists and is our own control. Published or other-model percentage gains are not multiplied into a forecast.


## Review — 2026-11-09, ornith-loop-1109: incorporate agentic research Q1000–Q1022

Read `results/ornith-agentic-speed-plan-2026-11-09.md`; reuse its research, but preserve the Strata-only scope. Sol verified q36 `match_len`/`pick_session`: reuse requires the entire held live-token sequence to be an exact prefix of a longer request; it is not arbitrary longest-prefix reuse or historical checkpointing. A valid append preserves both full-attention KV and recurrent state; mid-history edit, shortening, template/image changes reset. Native q36 has no ctxcp/cms/cram/SAVE/RESTORE checkpoint options. Copying an inactive batch slot clones whole held state, not a past checkpoint. Therefore current64K cold+twoappendturn diagnostics are the first test, using nativefresh/reuse counts. HTTP400 prevalidation does not itself clear nativeq36state; do not import llama-specific failure behavior.

Tail-Replay's research mechanism remains an unported lead: preserve fullattentionKV/originalpositions while rebuilding only recurrentstate from thetail. Truncating the entireinput to5percent destroys attention history too and is not a valid isolation test. No context/quality reduction is authorized as a silentoptimization. MTP uses q36`--mtp`, not llama`--spec-type`; native acceptance and heldoutcorrectness decide. Existing external regressions do not prove all future ngram/draft implementations impossible, but no unchanged failedarm will be repeated.

Placement predictions must use currentq36:8.71GiB GPUdenseweights,13attentionKVallocations includingunusedMTP,90/256slots withoutstream or80/256with1.72GiBstaging. The plan's29GiBexpertbudget/wholeCPUlayers describe anotherplacement and do not predictthisengine. Fp16KV savings atctx73728 withMTPallocated are1.828125GiB/session (calculated), not wholesaleexpertlayer migration. CPUcompute ceiling and CPUshare predictions remain hypotheses until measuredDTIME/trace. SmallerAtomic files have actualrowCPU/GPUparity tests but not wholemodelqualityacceptance.


## Autotuning execution plan — 2026-11-09

**Status: proposed adaptation; no autotuning search has been executed.** Based on the installed `local-model-autotuning` skill and source at `~/src/local-model-autotuning`, commit `557266c`. Its PolyForm Noncommercial license applies to reuse. This extends our existing Strata plan and preserves the populated 64K, correctness, 100 W and stability requirements.

### What to reuse—and what needs implementation

Reuse the finite single-parameter neighbor search, SQLite trial history, fixed quality reference, checkpointed frontier and explicit selection of a winning configuration. Preserve the existing llama protocol unchanged.

The supplied `ornith-64k-cpu-moe.json` is **not executable for this task**: its runner launches llama.cpp, and its CPU-layer/ubatch flags do not describe q36 placement. Source inspection found that `TuningRunner.run_trial` constructs a llama `ServerIntent`, invokes llama-perplexity and calls `/props`, `/completion` and `/slots`. Injecting a different server factory alone is insufficient. The throughput workload is a short integer prompt with 512 forced tokens, not a populated 64K coding conversation.

| Work package | Required implementation | Acceptance |
|---|---|---|
| Strata backend | Separate runtime/config validation, preflight, lifecycle, quality scoring and request measurement from the llama runner. | Simulated end-to-end search starts no real model, preserves trial artifacts and handles interruption. |
| Supported settings | Add backend-owned config keys and fingerprint serialization. q36 uses expert slots, CPU workers, chunk size, `--mtp` and explicit environment controls. | Unsupported settings fail before load; each neighbor changes one effective factor. |
| Trial ownership | Wrap **each trial** with `bench_record.py`, link its run ID to SQLite, and use exact named process groups. No generic orphan sweep may kill peers. | Ownership, stop flag, occupied port and guard failures stop the search and preserve partial evidence. |
| Device selection | Resolve the MI50 by PCI BDF `<pci-0b>`, checking device identity. Use that same device for VRAM, temperatures, clocks and cap. | Mixed NVIDIA/AMD fixtures cannot select the display GPU for any measurement. Missing telemetry fails closed. |
| Populated workload | Replace the short prompt with exact unique 65,536-token source context and agent follow-ups. Record native counts and timings. | A short prompt in a large allocation cannot qualify as a 64K result. |
| Quality scoring | Implement and validate native Strata teacher-forced log-probability scoring for the fixed 2,048-token PPL corpus. | Keep the immutable baseline and +1% PPL ceiling. Missing or invalid scores prevent search admission. |
| Evidence and selection | Use a distinct Strata-64K protocol ID, exact binary/model/tokenizer/image identities and trial configurations. Preserve old database history. | Resume retains the same reference; no automatic deployment or fabricated zero-quality scores. |

Relevant code boundaries: `autoresearch/tuning.py` (`TuningRunner.run_trial`, `measure_perplexity`, `run_search`), `core/search.py` (`SearchStrategy`), the config allowlist and `core/fingerprint.py`. Both allowlists and fingerprint export must understand Strata keys; otherwise settings are rejected or silently omitted.

**The quality backend is a real prerequisite.** Native q36 PPL support has not been established. Do not substitute top-1 agreement for perplexity, return a constant PPL, or remove the gate. Until a validated scorer exists, individual diagnostic runs can continue through our existing harness, but an accepted search cannot run through the framework. A different quality contract would require an explicitly different protocol and schema.

Add a genuine validate-only path: parse the plan and emit intended commands without starting child processes, loading models, changing policy or creating a tuning run. The existing trial command is not a dry run.

### Phase 0: obtain a stable baseline

The current streamed 64K run completed prefill in about 514 seconds but was killed after 74 generated tokens by the clock-pin guard. Its early approximately 5 tokens/s is not a stable baseline. The one bounded DPM-high mitigation is recorded as `20261109T1549Z-ornith-loop-1109-packed-high-64k`, with the same 100 W cap and unchanged guard. If it trips again, retain the latch and stop GPU search until the cause is addressed.

After stability is established, freeze the binary, model/shards, tokenizer, exact prompt, container, sampler, placement, cap and clock policy. Save one complete cold request and two complete append-only turns, including native fresh/reused token counts. The existing 30,000 MiB autotuner budget also needs reconciliation: current Strata allocation is approximately 32,680 MiB. Derive a consistent headroom policy and make placement fit it; do not raise limits simply to pass a trial.

### Phase 1: measure the workload we actually want

Freeze separate tuning and held-out coding corpora before search. Both must contain unique source and distant facts, with an exactly tokenized 65,536-token initial prompt. Allocate 73,728 cells to leave response headroom. Start with one user and one active session.

Measure two paths separately:

1. **Cold:** new state, populated 64K input, full prefill/TTFT, completed output and native decode time.
2. **Agent loop:** append assistant/tool/user turns, recording fresh versus reused tokens, warm TTFT and total answer time. Do not disable caching for this path. Identical-prompt repetition is not equivalent to append-only reuse in q36.

Use the same output limit across comparisons, initially 1,024 tokens for complete coding answers. A truncated answer fails quality acceptance and invalidates downstream conversation-quality claims. Forced continuation beyond EOS may be retained as a separate synthetic diagnostic, never useful-answer throughput. Mid-history edits and context-overflow recovery are separate cache-correctness cases; q36 currently has exact append reuse, not historical recurrent checkpoints.

The 2K PPL gate is only an auxiliary numerical check. Also require held-out code tests, long-range source facts, valid requested structured output, correct finishes and no guard trip. KV/state changes require native clone, multi-token and cancellation/recovery checks. Review generated code and execute it only in bounded fixtures.

At fixed context, multiplying TPS by configured context adds no useful signal. Keep a frontier of **completed decode TPS, warm-turn latency and memory use**, behind quality and stability gates. Preserve native timing; do not rank configurations by character estimates or SSE chunk timing.

### Phase 2: bounded memory and scheduling search

Propose **at most eight distinct configurations in the first wave**, including the baseline. This is not an exhaustive Cartesian sweep. Screen individually, then confirm the baseline and finalists with at least three matched cold-plus-follow-up sequences each, alternating their order. Configuration budget and repeat budget are separate. If repeats cannot be completed, leave the verdict inconclusive.

| Priority | Candidate | Question and prerequisite |
|---|---|---|
| 0 | Stable PACK + streamed-prefill baseline | Does it complete 64K generation and follow-ups without a trip? |
| 1 | Corrected borrowed staging | Can it recover the ten expert slots per layer consumed by 1.72 GiB staging? Apply the restore-before-rebalance fix and test completion/cancellation first. Include restoration cost in TTFT. |
| 2 | Corrected fp16 KV | Calculated saving is 1.828125 GiB per session at 73,728 cells with the MTP block allocated. Measure actual slots and speed; test attention and session-copy correctness. |
| 3 | Skip unused MTP allocation at MTP 0 | Does it return useful memory without changing answers? Disabling drafts alone does not skip the loaded block. |
| 4 | CPU workers 11, then 8 | Does reduced contention improve time per CPU expert miss? Extend to 6/4 only if evidence warrants it. |
| 5 | MTP 1, then 2 | Do accepted drafts outweigh draft/verification cost? Keep a matched MTP-off control and validate rollback/output correctness. |

These priorities can exceed eight configurations when variants and controls are included. Take the first eight eligible points, document deferrals, and reassess before a new finite wave. Keep unmeasured patches separate. A minimal correctness fix required to enable a feature is documented with that feature.

Later candidates depend on the remaining bottleneck: host embeddings; split fractions 0.25/0.5/0.75 with a valid routing profile and safe RAM tier; or prompt chunks 1,024/2,048/4,096 with measured VRAM headroom. Keep routing-profile training separate from held-out evaluation.

### Phase 3: independent quantization waves

Both smaller AtomicChat files have verification markers and selected expert-row CPU/GPU parity evidence. Each quant changes the model representation, so it needs a separate baseline/search. Compare held-out coding and long-context answers against the original IQ3 model before adoption: a per-quant PPL reference alone could conceal quality loss between quants.

Recompute actual dense, expert-slot and pack allocations after loading each candidate. The other engine's 29 GiB expert budget does not apply to current q36, which has approximately 13–15 GiB of expert slots. Check free space per mount before creating packs; no new model downloads are needed for these two candidates.

### Phase 4: kernels and deeper state reuse

Only after stable profiling identifies a material GPU attention cost, test head-first scheduling with unchanged arithmetic, then grouped KV reuse/coalesced K access. Q619 is an adaptation lead, not a validated GQA16/gfx906 implementation. If CPU expert work dominates, prioritize placement, quantization and scheduling instead. Summed wait-kernel durations do not establish removable critical-path latency.

Historical recurrent checkpoints and Tail-Replay are separate implementation projects. A valid Tail-Replay experiment must retain full attention KV and positions while rebuilding only recurrent state. Dropping 95% of the whole prompt is not that experiment.

### Promotion and stopping rules

KEEP requires correct output, repeatable benefit beyond observed noise, actual 64K occupancy, valid token counts and no trip. REJECT records the failed hypothesis and a concrete reopening condition. Infrastructure errors stop the search as INCONCLUSIVE. Missing quality evidence is QUALITY_UNGATED and cannot enter the accepted frontier.

Preserve the known-good binaries/configuration. Do not automatically replace Coder or publish an OMP endpoint. After each gain, profile again and choose the next bounded wave. Neither a trial budget nor exhausted neighbors proves physical optimality. The target remains 40–50 tokens/s with useful context, correctness and stability.

**Execution order:** stable 64K baseline → Strata adapter and quality capability → memory/placement screen → CPU/MTP tuning → independent quant-quality waves → targeted kernels/state reuse.

### Review — 2026-11-09, 7b972e: framework integration and safety prerequisite

The user explicitly requested the installed `557266c` framework. Reuse its search and SQLite machinery with a distinct Strata protocol; its short integer-prompt llama runner is not an eligible measurement arm. The existing evidence adapter and native PPL scorer are the integration boundary. Real framework PPL text has now been tokenized with the exported Ornith tokenizer: `run/ornith-assets/framework-ppl-7b972e.json`, 2048 tokens (recorded run `20261109T1832Z-7b972e-framework-corpus`). This is corpus preparation, not a measured PPL score. System Python lacked `regex` (failed run `20261109T1831Z-7b972e-framework-corpus`); the existing Strata venv succeeded.

The current live clock-trip latch remains a prerequisite to GPU work, not a parameter the search may optimize away. Current safety preflight passes, but historical fault-time raw throttle/VRM evidence is absent. Do not clear the latch merely because idle clocks or temperatures look normal. CPU-only candidate preparation can proceed; no accepted frontier or speed gain exists until stable, completed, quality-gated 64K trials are recorded.
