# Local model and engine history · workstation · 2026-12-27

**What survived:** Qwen4 and pruned DeepSeek 1214 have frozen local servers. Nano finished as a separate greedy server. All-expert DeepSeek and Hy4.1 reached usable test builds but were parked. The Qwen4 long-context swarm is **not** the installed server. The first big wins came from fitting the active weights and avoiding host synchronization. The later wins came from doing less repeated work **without changing the answers**. Several of the highest rates came from repeated text, not from solving a new task.

**Ledger cutoff: 2026-12-27 02:20:08 local time**, including the final Unbound decision. The separate Dec 27 MRI reruns that began arriving during verification are outside this snapshot.

This is a history of the recoverable local evidence, not a claim that every deleted file or undocumented run was recovered. It covers the named roots only. No new benchmark, model load, mount or drive survey. “Live” means a documented installation, not that a process is running. Dates are **first and last dated evidence found** (2026, month-day), not necessarily first download or final use. `≤` means known by that date. `stock` and `modified` weights are different comparisons. November run names often use UTC, document dates sometimes local time; one late-night run can appear under two dates.

**How to read the numbers.** Unless tagged otherwise, recorded speeds, timings, errors and scores are **MEASURED** on this PC. Decode in output tokens/s, single sequence unless noted. `pp` = input tokens/s, `tgN` = N generated tokens; `TP` = cards sharing each layer. MTP, DSpark and DFlash propose tokens for verification. A suffix hit copies a proposal from text already seen. Throughput over active steps excludes cooling where stated; wall includes it. `K` in run names may denote a reservation, not the populated prompt. **DERIVED** = computed from measurements or a bound, **SIMULATED** = forecast or counterfactual replay, **unknown** = evidence insufficient. Goals aren't results. **†** = secondary or single-source report, or provenance not independently resolved. Multiple summaries of one run are not replications. The [evidence register](#evidence-register--attempts-not-wins) indexes individual runs and decisions, including failures. No prompts or model outputs are needed to read the history.

## Overview

Best supported examples by workload, not an all-time leaderboard. A smoke, a repeated-code peak and a completed agent task are different results. A date after testing may record archival or removal only.

| Model / engine | First → last evidence | Outcome and best supported measured example | Why it stopped or changed |
|---|---|---|---|
| Qwen3.8 Flash-Next GSQ Q2_0 / UD-Q2_K_XL, llama.cpp → Strata | 11-07 → 11-09 | Q2_0 one MI50, MTP 38–42 at 8K; Strata 0.2.12 35–38. UD 21.12 with CPU experts | Replaced by Coder and larger resident runs; first Q2 shard removed |
| Flash-Next Coder IQ1_M; IQ3_XXS and UD-IQ2_XS alternatives | 11-08 → 11-13 | Coder one card ~51 at 32K with KV resident; partial alternatives dropped | Capacity and placement mattered more than storage; current Coder copy unknown |
| Flash-Next UD-IQ3_XXS, Strata / Universal | 11-13 → 12-11 | Two cards: 75.49 diagnostic at 32K allocation, 69.45 at 110,731 input, 48.1 real OMP | Universal strict parity not closed; later file status unknown |
| Ornith 1.5 35B-A3B IQ4_XS | 11-08 → 11-08 | Vulkan, one MI50 85.91 tg128; 84.9 tg1024 after cooling | Guard tripped in soak; weights and draft deleted |
| Ornith 1.5 122B IQ3/AD mixes, AD-D4, q36 → native VegaJet | 11-08 → 12-26 | llama.cpp real turns ~46; TP3 pinned 177.54 raw tg128, **420.64 repeated code** tg512 | Native reference and fixtures; new families displaced it. Full weights now unknown |
| DeepSeek V4.1 Flash 1017 Coder IQ2_XXS, Strata | 11-09 plan, 11-13 run → 12-24 | Two MI50 + RAM, 41.6 short†, 35.84 at 65,008 input, 256 output | Fixed-placement reference reached; corrected memory errors; superseded by 1214 |
| DeepSeek 1017 UD-IQ2_XXS / IQ4_NL Engram | ≤12-04 → 12-24 | Full UD run unknown; do not borrow Coder results | Inaccessible volume at cross-check, later deleted |
| Castagna Veloce Qwen3.8-27B | 11-14 → 12-27 | TP2 MTP2 56.66 author suite at 150 W; 47.68 at 100 W with 262K allocated; 23.1 near 250K occupied | Qualified, later retired; Hitachi copy reported |
| Flint Q4/Q5/Q6/Q8, v2/v3, DFlash, Universal | 11-15 → 12-26 | Q4 DFlash 98.8–111.6 in OMP; Q8 patched 112.55 near 23K, **task not qualified** | Q8 launcher mix-up, later retirement. SATA Q8 removed, Hitachi copies reported |
| Qwen2.5 0.5B Q8 and Qwen3 30B-A3B Q4 | 12-01 → 12-27 | Dense and one-layer MoE GPU reference checks; no full-model speed | Test fixtures, not servers |
| Hy4 Flash AD-IQ2 / Q3_K / Q4_K_M / DFly2 | ≤12-04 → 12-27 | Universal TP3 AD-IQ2 9.69 raw over 64 tokens; later 69.415 ms/token ≈14.41 **DERIVED** in short paired test | HTTP failure, files not interchangeable, superseded by 4.1 |
| ERNIE 5.5 Flash Preview IQ2_XXS → FP8/VJPack | ≤12-04 → 12-27 | Conversion and tiny parity experiments, full speed unknown | Tensor map then activation/parity failure; USB archive |
| Ling 3.2 Air Q3_K_M / Q4_K_M | ≤12-07 → 12-27 | CPU partial match; **85.9 invalid**, reliable full rate unknown | GPU argument bug, no verified recovery located; Q4 archived |
| Kolibri 1.1 Q4_K_M; GLM-5.2 Colibri; GLM-5.3 Flash | ≤12-04 → 12-26 | File, staging and adapter evidence; speed unknown | No qualifying local inference found |
| Bonsai / Bonsai2 27B | ≤12-04 → 12-20 | Runs mentioned in audit, rate and backend unknown | Old demo on Toshiba; no result recovered |
| Faster Whisper Large V3 / Turbo; Parakeet + Silero | 12-09 → 12-27 | Turbo transcription on RTX 3070; Hex dictation reported active† | Separate speech tools, not retired with LLMs |
| Qwen4-35B-A3B Q8 / UD-Q4_K_XL / ablit | 12-04 → 12-27 | Fused ~310 on seven short texts; modified weights live 309.8 on one 300-token reply. Swarm 30×118K exact 48.1 each active, **23.8 wall** over 60 s | Live short context kept. Long swarm below target, work closed |
| DeepSeek 1214 D / E / GIGA FITQ + DSpark | 12-14 → 12-27 | E 117.21 Prose64, GIGA 289.77 repeated 128; frozen HTTP GIGA 111.2 prose, 139.8 SQL | GIGA retained for quality; E and overlays retired; further work moved to all experts |
| Mistral 5 Nano / NemoChonk 95B-A7B | 12-21 → 12-22 | TP3 r7 greedy, 14 prose prompts **214.3 raw / 272.3 MTP**, four active chats 154 each MTP | Finished; 2× MTP missed, retraining declined |
| Muse Glimmer 1.5 30B INT4 + DFlash-2 | 12-22 → 12-22 | TP3 short 220 solo; 67.9–70 **each** with four | Far below swarm goal before long context; deleted |
| DeepSeek 1214 GSQ-RCO IQ1_M → IQ1_S, all experts | 12-23 → 12-26 | M ~46 raw†; S 75.2 plain at 1,200, 68.4 plain at constructed 1M; clean paper spot 90.5 drafted, mixed ~76 **DERIVED** | M removed. S parked below 100 mixed; staging not main |
| Hy4.1 Flash IQ3_S + DFly2.1, then Unbound overlay | 12-24 → 12-27 | Stock 148.8 raw, 217.8 drafted code, 278.9 copy-edit, 541.4 steady pp. Unbound mode 26 pp 421 including switches at 1,900 (454 mode 32 rejected) | Parked; merged limit 2,048, longer correctness unresolved, later needle tests failed |

### Source keys

- **I** [AI-MODELS.md]($HOME/AI-MODELS.md), Dec 20 inventory with later edits. Specific dated removals and run logs take priority over old tables. **C** `$HOME/.claude/projects/`; `C/ai` below means `-srv-ai/memory/`, `C/home` means `-home-user/memory/`. Transcript IDs are filename prefixes in the corresponding project, searched only for gaps.
- **L** [$HOME/local-ai]($HOME/local-ai); **B** [results/benchmarks.md]($HOME/local-ai/results/benchmarks.md); **R** [results/RUNS.md]($HOME/local-ai/results/RUNS.md); **T** `L/docs/vegajet-truth/` (numbered documents, some links stale). **V** `/data/vegajet/`.
- **P** `/srv/dev/projects/`; **U** `P/vegajet-universal/`; **F** `/srv/dev-bulk/builds/`; **W** `/srv/ai/work/`; **S** [/srv/dev-bulk/vj-ds41-swarm](/srv/dev-bulk/vj-ds41-swarm). Paths outside the evidence roots are **reported locations**, not independently inspected. No inference from mere presence of a reference checkout or a community benchmark.

## Timeline by date

| 2026 | Change and evidence |
|---|---|
| Nov 07–08 | Single MI50 Vulkan baseline → working container HIP → mixed RTX/MI50 placements, expert cache, MTP, Furnace and native Strata. Ornith thermal soak forced a fan retest. B:1–1002. |
| Nov 09 | Coder resident vs streaming KV; isolated decode and storage sweeps. Ornith packed startup, slow 64K prefill then clock stop. First three-card DeepSeek plan was **not a run**. R, L/FINDINGS.md:43–60,658–747. |
| Nov 11–12 | Repeated windows, clock pinning and SMU tests; hidden memory-regulator sensor and a second trip mechanism identified. An idle limit probe crashed the kernel. L/FINDINGS.md:778–882, L/docs/mi50-vrmem1-clock-collapse.md. |
| Nov 13 | Two-card Strata DS41 Coder: DSpark isolation, clock, CPU experts, caching and single global run; full-context configuration and tool-call smoke. Flash-Next OMP vs direct replay. B:1594–1654, R. |
| Nov 14–15 | Flash-Next 262K capacity and KV A/B, Castagna cold timeout and split experiments, Flint controls through v3, Ornith prefill race, page fault, MTP and prefix investigations. B:1655–2482. The Nov 15 file truncation and restoration are recorded at B:2028,2150. |
| Nov 16–17 | Ornith sampler/attention diagnostics. Castagna faithful reproduction, TP2, depth and power sweeps; client timeouts and abandoned 250K Q8 trials kept. B:2483–end; L/FINDINGS.md:1016–1028. |
| Nov 18–24 | Sparse model records. Board changes Nov 22 and 24 documented in `L/docs/system/workstation-mi50-system-setup.md`; no interpolation of rates across them. |
| Nov 25–30 | Native Ornith alpha snapshot `75c4a64`, x16-pair retest and three-card work, GDN order, MTP gates, rejected boosters, v0.1.1/2. `P/vegajet-v011-integration/tp-x16`, T61,64,65. |
| Dec 01–02 | Pinned TP3 scorecard, GPU matrix and dense/MoE portability fixtures. `V/campaign-2026-12-01-*.steps`, `V/rig-results/2026-12-0{1,2}` and T15,46. |
| Dec 04–08 | Replacement card acceptance, Qwen4 launch and TP work. Universal op lowering, attach, direct numerical and separate HTTP gates. Hy4 recovery, multi-model aliases, W4A8 prefill and straight verify. `L/docs/system/`, U/docs/qualification. |
| Dec 09–13 | Speech transcription; native IQ kernel trials, ERNIE refusal, Hy4/Qwen sibling controls; vLLM queue resets led to CPU drain/retention work rather than a speed result. F/vj-native15-*, F/vj-rescue-1213. |
| Dec 14–16 | Ling/ERNIE verified downloads and parity investigations. DeepSeek 1214 packing, Engram, calibration and opcode work; first integrated subsystem in S/repo `0e74636`, binder `686123f`. |
| Dec 17–19 | Pruned DSpark bank remap `bbb8a5f`, raw and multi-row kernels, prefix restore, DSML tools/thinking and service changes `57fc767`, `466b443`. S/wave*, S/w*live*, S/w94_final_zero_flag_cert. |
| Dec 20 | D/E/GIGA quality and speed comparisons; suffix reconstruction changed the conclusion. Ling and ERNIE pack moved to USB, Seagate Flint Q6 removed. S/SESSION_STATE.md, S/HANDOFF.md, I. |
| Dec 21–22 | GIGA T3 versus faster but damaged Q2, then frozen server. E and Q2 overlay retired. Nano built and finished; Glimmer retired; new Qwen4 engine race. |
| Dec 23 | Qwen4 fused release. All-expert DeepSeek M verified, then replaced by S the same day. `W/deepseek-v4.1-flash-1214-gsq-rco-iq1m/REMOVED.txt`. |
| Dec 24 | S card bring-up and draft choice. Hy4.1 work starts. Owner narrows model set; 1017, old overlays, SATA test packs, Flint and Hy4 SATA copies removed. I and C/ai/models-to-keep.md disagree on one Coder copy. |
| Dec 25 | Qwen4 swarm mixed-row corruption traced to exchange storage. DeepSeek near-tie checks, RAM and draft limits; Hy4.1 faults and new scoring loop. Project trial ledgers below. |
| Dec 26 | Modified Qwen4 becomes the only installed weight set. DeepSeek S parked; Hy4.1 stock merged reader cleared only for short prompts. Hitachi deletion proposed but not completed (`C/-srv-ai/92fa0825…`). |
| Dec 27 | Qwen4 exact/turbo certification and removal of expert skipping; Hy4.1 overlay, confidence, INT8 and failed needle runs. Last ledger events, not a new benchmark for this report. |

## Model histories and evidence

### 1 · Flash-Next: three different weight sets behind similar names

**Nov 7–8, GSQ-RCO Q2_0.** The 20-layer Vulkan smoke was 5.64 tg8. Host ROCm 6.4.1 aborted because rocBLAS lacked the gfx906 Tensile library; HIP itself was not broken. The 6.4.4 gfx906 container got 9.97 tg32 / 40.26 pp512. These different prompt lengths do not establish an A/B gain. Forty layers reached 17.26; keeping just selected experts on CPU reached 25.56. The file included a lazily accessed n-gram table, not a second dense model. `file_type=41` was Q2_0, **not** Q1_0. The installed Rust wrapper and native Strata were different engines.

- Cache helped one mixed-placement run (24.72 → 29.72) but the graph trace caught a host rendezvous: selected IDs copied out, host synchronized, misses uploaded. The RTX 3070 joined some runs; two mixed runs are not a with/without comparison. KV, ubatch, split, power and MTP experiments are at B:102–858. MTP depth 3 gave 38–42 near 8K and 28–30 near 68K. Identical flags could vary by 27.8%†. Cold and sustained performance were distinct.
- Furnace `a957a08`, same container: 15.26 versus upstream 25.81 decode, 163.1 versus 208.1 pp. Its apparent 245.3 pp was withdrawn; the standalone draft failed. Strata 0.2.1 helped pp (up to 348) but decoded at 21–22; 0.2.12 reached 35.4–37.7. The owner's 40 at full length is a report, not a recovered full-depth trace.
- UD-Q2_K_XL was **loadable**, not corrupt. With a substituted table it gave 20.06/21.12 for 24/20 CPU-MoE layers; not evidence that publishers' tables are interchangeable. That copy and partial ISTA IQ3_XXS were removed Nov 8; partial UD-IQ2_XS v3.1 and GSQ Q2 shard 1 Nov 9. The shared ISTA table was retained for Coder. `L/FINDINGS.md:203–225,486–549,581–588`, `L/START-HERE.md:122–131`, B:366–383,606–626,859–947.

**Nov 8–9, pruned Coder IQ1_M.** Native IQ required speculation, so there is no clean draft-off gain. One note blamed the 3.83 collapse on streaming KV, but the same 32K window retested at 35.7 cold then 46.8. The window alone does not explain the collapse. In a separate fresh-server 261,000-input run, cold decode was 8.4 for 64 tokens, follow-ups 41.3 and 31.8 for 256 each. Memory clocks dropped during the cold turn; causality unresolved. At 128K the prompt composition also changed the result. See B:1028–1113 and `L/results/fix0-262k-uniq-cold.json`. With KV in VRAM, draft depths 2/3/4 gave 47.7–48.8 / 50.0–50.9 / 51.3–51.7 around 32K; no compelling reason to deepen. Disk vs ext4 vs RAM, n-gram placement, lookup, packing, prompt FP16, dispatch/ISA and no-row-cache tests: B:1003–1113,1197–1468, `L/results/btnlk-matrix-*.tsv`, R `d476e7`. The separate isolated Q2 run at 100 W did 21.901; the earlier boot-default-power window is not a valid cap comparison. Do not assign Coder's later speeds to the larger model.

**Nov 13–15, UD-IQ3_XXS.** Keeping all routed experts on two cards mattered more than changing llama.cpp forks. `P/omp-model-bench-1a373e/flash-32k-ab/{results.json,engine.log}` and R `2330Z-ce818f` give 75.49 in the smaller reservation. Matched OMP/API decode was 42.1/42.2; API reused 11,106 of 11,113 inputs, explaining the misleading first-token improvement. The window tripped, not a complete qualification. B:1655–1770 and R show the successful real OMP run after router refusals and an interrupted turn: 526 outputs at 48.1 with **2,578** input, not 262K. At 249,444 input pp was 538.9, but seven output tokens and a missing needle prove capacity only. At 110,731, INT8→FP16 KV improved 48.97→69.45 with more accepted drafts despite slightly slower pp. Stock vs mx-llama under CPU offload: 25.38 vs 25.05, Castagna `3483d46` couldn't load this GGUF. Later Universal HTTP smoke did not pass strict `fib`; the 640-wide FF partition failed native K alignment (U/docs/qualification/SPEC00_HY4_RAW_M1.md). No later complete library set verified here.

### 2 · Ornith and the origin of VegaJet

**35B-A3B** was the cooling test, not the later 122B scorecard. Full-offload Vulkan pp512/tg128 1,291/85.91; the long soak hit 80°C HBM and 98°C junction and stopped before tg1024. Fan retest gave 84.9 tg1024. The Windows-era pack and drafter were removed. B:50–101, L/START-HERE.md:150, L/FINDINGS.md:203–214.

**122B, Nov 8–16.** IQ3_XXS-B, mixed AD-IQ3_XXS/IQ2_S and AD-IQ2_S/IQ2_XS were considered or fetched; no comparable rate for each mix. The shipped Strata q36 build excluded IQ3_XXS from the Down whitelist (`iq_kernels.cu:850,852,3381` at `99866a47`), and the CPU native expert buffer allowed 1,024 bytes where 1,168 were required. The port also needed cuBLAS mappings. This was a load barrier, not a timing (B:1063–1081). The llama.cpp host attempt blocked; b11857, one MI50, 22 CPU-MoE layers and FP16 KV did 16.5–17.4 on 4K follow-ups. Packed Strata startup hit host/container memory constraints. Streaming got through 65,536 inputs but the clock guard killed decode after 74 outputs. `L/results/ORNITH-122B-MI50-REPORT.md` contains **external** numbers and estimates, not this run. B:948–1002,1114–1147,1469–1559 and L/FINDINGS.md:658–747.

**AD-D4, two cards.** Furnace llama.cpp without speculation delivered ~46–48 on real agent turns. The q36 benchmark's 65.4 with three drafts was not a real-turn baseline. On a 28,167-token prompt the six-flag bundle moved plain 28.3→29.8 but MTP3 took it to 18.8. Depth alone did not determine acceptance; the earlier “wins at 16K” conclusion was reversed. On a separate 40,856-input API case the saved value is 32.19 (`P/omp-model-bench-1a373e/ornith-long-api/result.json`). B:1771–1973,2093–2149,2249–2277, T21–22.

- Split expert MMQ helped pp, but the two-card prompt pipeline was only correct with the hash instrumentation synchronizing both streams. Without it only 2/4 long tests passed. A separate 262K startup page fault followed `SPLIT_MMQ` at layer split 26 even with 8.6 GB free; split 25 passed. This isolates the path, not the exact offending instruction. An earlier empty-log ladder was a nested-lock timeout, not a GPU fault. B:2159–2248,2278–2317.
- Prefix reuse: disabling client pruning did **not** fix the 219 s reread. `Engine::match_len` required the entire saved prefix. A real tool reply was emitted in two pieces that retokenized differently (ID 28 vs 20741); neither lost client text nor stripping reasoning explained that case. `host_logits()` also copied almost a megabyte synchronously per step (16.66 of 33.86 ms/token†). The later bucket-ladder test refuted it as a throughput lever. Prefer L/FINDINGS.md:973–1028 and R `2142Z-d40a54-ornith-prefix` over early theories in `L/results/ornith-prefix-reuse-d40a54.md`.

**Native, Nov 25–Dec 2.** VegaJet moved to direct queues, sharded work and GPU exchange. Alpha TP2 159.33 default raw, 165.22 fast raw; DFlash2 alone 217.60 and Hybrid 357.07 on repeated code. Separate lossless x16-pair retest ~152, not a regression measured under identical switches. TP3 v0.1.2 175.6 raw, 418.2/412.0 repeated tg128/512. The pinned v0.1.3 matrix gave 177.54 raw and 413.65/420.64 Hybrid; the 128 Hybrid comparison missed its tight release gate. **100% suffix hits** in the latter trace; the separate prose K=4 row says 164.19 and `lossless=4/129`, not exact prose at 420. See `P/vegajet-v011-integration/{public-v012/README.md,tp-x16/docs/kb/EXPERIMENT_HISTORY.md}`, T46,61,64,65 and `V/rig-results/2026-12-02/golden/gpu-matrix-tp3/tp3.{log,json}`.

Megakernel A/B/A/B 174.41/151.63/174.14/151.53: fewer grid barriers didn't pay for slower fused stages. GU_PAIR/GU_STREAM variants, single-group Top-8, acceptance-biased expert routing, BF16 stochastic state, wire compression, TreeWY and small LRU variants were not release wins (T61 §§2–3). Matching reduction order in GDN and fixing verification mattered more. I still lists an MTP sidecar, micro/TP fixtures; the complete AD-D4 set in the older handoff is not confirmed today.

### 3 · DeepSeek 1017 is not the December pack

**Nov 13, `strata-dsv41` gfx906.** The Nov 9 plan and a different owner's one-card 23 are not local evidence. Coder used GSQ-RCO IQ2_XXS, disk-backed IQ4_NL Engram, CPU cold experts and two MI50s. The local llama.cpp-ds41 reference was only 1.2 decode on its short gate†. Initial 24.69 without DSpark vs 38.22 with it moved experts to RAM. Same placement, loaded but disabled, gave **20.88** and the same 128 output IDs as drafting. The discrepancy at token 57 was placement numerics, not proof of a faulty verifier.

- The first 64K comparison was confounded. At fixed placement, 100 W and Q8 draft: **16.83 → 29.36/29.43**, all 256 IDs equal. With caching the repeats could diverge. The smaller IQ3_XXS draft freed slots (2,073→1,847 CPU experts); short Q8/Q2_K/IQ3 drafts 37.3/41.0/41.6†. AVX2 CPU work helped. Original graph capture covered synchronous one-token steps, not default async or multi-token verification; the patched cache+graph+chunk run did 32.31 at 4K, not proof of an isolated graph gain. `DS4_PROF` faulted during pp.
- At 150 W the 65,008-input pinned run reached 35.24. Global `8e872261`, `DS4_MV_R=2` and attention reuse, no cache: **175.86 pp / 35.84 decode** with the same IDs as the earlier integration run. One cross-binary run, not a proved improvement. The normal tool client worked with 1,048,576 configured; no populated-million result. Corrected memory errors increased; functional success did not resolve hardware stability.
- Sources: B:1594–1654; R `0151Z`, `0157Z`, `0723Z`, `0732Z`, `0741Z`, `0916Z`, `1258Z`, `1521Z` on Nov 13; `L/results/dsv41-speed-findings-80346f.md` §§1–7 and final addenda; `P/dsv41-offline-8122db/{HANDOFF,GRAPH-80346f,CPU-IQ-80346f}.md`. Offline branches, proposed RTX pp and DSX placement studies aren't additional successes.

The general UD-IQ2_XXS GGUF was separate. A visible Engram shard plus DSpark was not a complete checkpoint; the Dec 11 cross-check couldn't resolve the base. I records Hitachi deletions Dec 24. **Conflict:** I says both incomplete Coder archives were removed; `C/ai/models-to-keep.md:12` records cancellation on the second drive after SATA errors. That copy's fate is **unknown**. No legacy drive was searched.

### 4 · Castagna Qwen3.8-27B and Flint

**Castagna.** A verified SSD didn't cure a short client timeout during cold graph preparation. A longer timeout produced capped coding replies, not a test pass. The Nov 15 authoritative controller failed; later runs, not that failure, supply the rates. Layer split plus MTP2 remained a rollback. A faithful Veloce tensor run reached **56.66** at 150 W, not the author's 69.5. At 100 W affinity barely moved 47.98/47.95; CPU pinning and optimizing all-reduce weren't the explanation. Plain / MTP2 / MTP3 / MTP4 gave 31.26 / 47.92 / 41.04 / 41.50. More guesses cost more than they returned.

At 262,144 allocated, FP16 and Q8 KV qualified on the suite: 3,033 in 63.61 s vs 2,995 in 63.54 s, or **47.68 vs 47.14**. At 125,013 occupied, **30.26 vs 26.21**. FP16 reached 249,975 (23.1 decode); two Q8 schedules ran out of window, **not OOM**. A stale container and an evidence-path defect also invalidated windows. B:1729–1749,1888–1897,2368–end; `P/qwen-mi50/FINAL-REPORT-20261115.md`; `P/qwen-opt-854091/{SESSION-SUMMARY.md,batch/runs/20261116T0{218,349}Z-tensor-12k/window.log}`. Log directory dates differ from narrative dates. I: `castagna/qwen3.8-27b`, projector and MTP; Dec 26 read-only volume blocked cleanup.

**Flint.** Q4 single-card 57.9–58.6 short, ~53 at 23K; layer split ~57 and ~51.5. Q5 58.8–59.5 but only 8K in that setup. Q6 copies are not a speed result. Generic TP-AMAX 43.96, host staging; n-gram lookup accepted 3/493. PolyStrata build failed at 79/149 on q36 cuBLAS symbols. v2 repack cost ~1.6 and a first-request spike; repack off 59.04–59.21. v3 custom gfx906 MMVQ, grouped paths, AMAX and Q8 activation cache reached 78.7–83.5 in OMP; own-head DFlash dual 98.8–111.6. Different controls: not an isolated kernel speedup.

The supposed flags-off `glu=2` crash was 11 failures in 138 completed rows, routed Q8/Q5 tails with 17 rows, NaNs/large errors. Flags on passed; an uninitialized read was suspected, not proved. The Q8 launcher then ran an **old v3 binary** for the option sweep. Its 93.98–99.02 and passing tasks cannot qualify the patched binary; `MMVQ_EXT` didn't dispatch. Patched Q8 at ~23K did 112.55 over 4,071 outputs with 0.647 draft acceptance, but stopped mid-task. Later Universal TP3 Q8 raw 73.1 is another path. Q4 remained the earlier default. Sources: B:1974–2027,2322–2367; T26 §§1b,5b, T27, T44; L/FINDINGS.md:946–971; `P/flint-q8-impl-b66928/{HANDOFF,GATE-REPORT,OFFLINE-REPORT}.md`. I's seven-file table predates SATA Q8 deletion; last evidence retains Hitachi Q4/Q5/Q6/Q8 and small fixture files, not seven current large files.

### 5 · Universal, early Qwen, Hy4, ERNIE and Ling

**Portability was tested in stages.** Dec 1 VJ-205: Qwen2.5-0.5B-Instruct Q8 dense cosine ≥0.999998; Qwen3-30B-A3B Q4 one-layer MoE ~1.0. These are comparison tensors, not complete 30B generation. `V/rig-results/2026-12-01/{VJ205_DENSE.json,VJ205_MOE.json,MR-VJ-205-234806.log}` and T15. VJ-201 packs and Ornith micro files are fixtures. `qwen35`/`q36` in the old code often denotes an architecture or backend, not evidence that another full Qwen3.5/3.6 checkpoint ran.

Dec 5–8 Universal: metadata → lowering → attach → token parity → HTTP were separate milestones. `21f2e54`, `68a78bb`, `6c2cca9`, `4fc2d14`, `32d3502` in S/repo record TP splits, Qwen goldens, Hy4 fixes and added adapters/aliases. The archived HTTP smoke completed Flint, Qwen4 and Flash-Next, **not Hy4**. A raw prompt vs chat-template character mismatch was not a strict oracle. T00:37–41,117–131; U/docs/qualification/{EXPERIMENT_LOG,SCORECARD_TP3,SPEC00_HY4_RAW_M1}.md. Different community rigs, downloaded plans and unbuilt blueprints are excluded.

**Hy4 Flash.** AD-IQ2 used absorbed MLA, iHC, Engram and packed routed experts. `ce9f1c0` removed the costly attention path, `f23ad30` corrected reduction length, `e4ed926` shortened attach from ~220 to 88 s. Mimicking FP16 attention rounding helped `kpool-16` but hurt `kpool-4`, reverted. HTTP attached in 86.47 s then lacked a stream terminator. The lossy Q2_DOT8 expert route got 10/16, first difference step 4. Preserving IQ experts (`e947fc3`) gave strict short raw gate 16/16, 105 ms/token at 16 outputs, 103.2 at 64; the 11.8 token/s eight-output result is a smoke. In the Native15 sibling trial, paired IQ grid reads plus DPP gave 70.608 / **69.415** / 70.548 ms per output, Hy4 only; Qwen controls disagreed. Reducing groups from 240 to 128 increased latency; an attention split failed six of seven constant-score cases. Structural adjacency did not prove safe fusion. See `F/vj-native15-cont-1212/{Native15-local-results.md,evidence/final846-hy4.log,evidence/N04-results-68.jsonl}` N01–15 and U experiment log. Q4_K_M had NTFS link records where GGUF data was expected; Q3_K and DFly2-B6 remained separate. AD-IQ2 removed Dec 24. No speed attributed to the Q3 or standalone draft.

**ERNIE 5.5.** First failure, five IQ2_XXS shards: 74 missing, 168 wrong shapes, 1,030 unexpected (`F/vj-native15-cont-1212/evidence/N11-86d-ernie.log`, N11 handoff). A registered `ernie5_5` alias didn't fix tensors. Dec 14 FP8 download 142/142 verified, **93,404,298,248 bytes** converted payload, not a measured 78 GiB VRAM allocation. `W/{install-models.log,verify-final.log,ernie-convert.log,ernie-wx.log}`: projection check used synthetic activations.

On the scaled tiny fixture GPU and CPU agreed up to the FFN, then `ActMulQ8` used SiLU where the SiTU gate needed sigmoid, multiplying by `g` twice. Compare `F/vj-models-prep/ops/kernels/vj_ernie_math.hpp:45` with corrected `vj_universal_vm.hip:470–475`. `docs/HANDOFF-ernie-gpu-parity.md` there reports max discrepancy **8.78871** versus tolerance 0.00602 and argmax 60548 vs 22626†, unchanged after rebuilding. Stale object suspected, not demonstrated. No full-size throughput recovered. I and C transcript `00cc9d4d…`: FP8 Toshiba, pack plus tokenizer files USB, tiny tests separate.

**Ling 3.2 Air.** Q3_K_M CPU cross-check: in `F/vj-native-ling/q3-{pinned,native}-prompts.log` two of three two-token sequences match; third reference `[1210,11]` vs native `[265,25]`. Early layer router matches (`q3-final-early-same.log`) do not settle final logits. Q4 download verified 3/3 (W logs). `C$HOME{epoff-kernarg-bug,pre-gu-fusion,launch-accounting,verify-m-harness}.md`: the **85.9** W01 result was garbage. The KFD path took a VM slot instead of a by-value argument structure for epoch-dependent standalone KDA/FFN post launches. Zero dimensions silently skipped output. The offline fix supplied direct host arguments and mirrored the epoch; residual reduction ordering also changed. The mock path read different bytes. Dual Q8/W4 inline definitions and non-multiple-of-eight emulator tiles could invalidate the test itself. No subsequent verified full run found. Q4 archived on USB; Q3 disposition unknown.

**vLLM and automation.** `P/vegajet-vllm-plugin/README.md` targets Qwen4 Q4 TP2, not general proof of acceleration. Dec 13 `F/vj-rescue-1213/{R0-QUALIFICATION.md,RESCUE-CLOSEOUT.md,r0-kernel.log}` documents queue preemption failures involving vLLM workers, resets, a slow-client termination reproduction and offline drain fixes. The log attribution does not establish a model-kernel cause or a live qualification. The native VM, wrapper, operator harness and product server should not share a score.

### 6 · DeepSeek V4.1 Flash 1214: the pruned line

**Source and fitting.** I describes 48 source shards: the final two are external Engram shared with the source, not another full model. Pack D/E used 5,440 retained experts, E uniform 136/layer; GIGA signed FITQ T3/32 used **6,248**, unevenly distributed. It traded uniformity for more coverage in a smaller pack. `S/repo/docs/DEEPSEEK-V41-MI50-RECIPE.md` distinguishes saliency, calibration KL and task accuracy. No “times smarter” conversion is valid. `S/HANDOFF.md`, `SESSION_STATE.md`, `s3_lanes_w27/run{11,12}*/SCOREBOARD.md` are different snapshots:

| Pack | Reported overall KL† | Measured short probes, not a populated 1M test | Decision |
|---|---:|---|---|
| D Q3 | 0.4808 | Prose64 79.35, repeated 128 219.37, warm code 193.18 | Earlier raw headline 106.71† is not the W94 repeatable raw control; W94 confirm raw 72.11. D exceeded the planned long-context per-card budget. |
| E Q3 refit | 0.4916 | Session snapshot prose 114.92, code 134.22; W27 clean 117.21 / 137.77, repeat 286.36 (instrumented 288.90) | Speed winner on that prose, not quality winner. Removed Dec 22. |
| GIGA | 0.2082 | W27 65.72 prose / 118.86 code / 246.91 repeat. W31 72.20 warm prose / 133.56 warm code / 289.77 repeat | Kept for quality; more experts, not full coverage. |

`S/s3_lanes_w26/w26_06_prose_accept_forensics/{RESULT.md,comparison.json}`: three suffix-only hits on a repeated phrase favored E. Neural first-match rates were close. The W31 handoff is a **composite**, not a single run: `S/s3_lanes_w30/live_w30_clean/rpc_results.jsonl` has 289.77 repeated / 133.56 warm code; `S/s3_lanes_w31/live_aql_concurrent/rpc_results.jsonl` has 72.20 warm prose and 288.47 clean repeated. `S/s3_lanes_w34/w34_diag_04_astra_raw_m1_120toks_diagnosis/DIAGNOSIS.md` distinguishes D's 106.71 from E's target and GIGA's actual raw test. W31 recovered standalone raw 25.02→66.14 by handling ragged shapes in the fused path; it cut 866→543 dispatches **and changed the work**. `S/HANDOFF_W31.md`, `w94_final_zero_flag_cert/client.log`, `w94_live_superstack/client.log`: identical output hashes did not make a stack faster. LoRA recovery and DSpark alignment runners, REAP masks, Qronos/refits and the smaller test packs appear in S/stage3*, S/s3_lanes* and the recipe §§3B–retest. No proved held-out general uplift for a separately trained draft was located.

**What the traces ruled out.** `S/PROVEN_MOVES_AND_DEAD_ENDS.md`, `S/repo/docs/kb/MEASURED_LESSONS.md`, `S/math_engine_workers/scratch_BENCHMARKS.before.md`, `S/Q2_{SENSITIVITY,WHT32}_REPORT.md`:

- Standard T3 ~66 raw. Unpacking limited effective bandwidth. Q2 ~89 but KL **0.228**, only **84.7%** same top token against T3, versus limits 0.035/96%. No-rotation Q2 produced gibberish. Tensor cosine and Hadamard probes weren't an end-to-end pass. Q2 overlay removed.
- Put arguments on the device, not the queue ring: ring relocation gave 71.09 vs 71.03 raw and slower verification. More than 40 reduction tiles won a card-local test but moved verification **34→44 ms** over the asymmetric PCIe links. A serial per-head attention screen went 63→2,124 µs. Persistent replay without template reuse fell to ~39; with reuse ~66, no gain. Removing 240 launches alone did nothing. Fixed grids still paid for skipped experts.
- Quantizing activations once, wide loads before waiting, pushing partial sums while GEMV ran and prebaking draft packets paid off. `fitq_shared_gu_v2` was wrong and slower; 40-layer compaction broke argmax; fused shared/MLA, GU prefetch/pair variants and `sol_csa_v2`/`sol_dual_v2` lost. `S/HANDOFF_W36.md` separates single-card pp kernels from full-model runs.

**Dec 22 deployment.** `S/math_engine_workers/w22_final/README.md`: older cache path disabled for a fault; oldest path slow above 512. Wide reader, lookup read-ahead, separate raw plan, heat pauses and prompt cache survived. Drafted answers weren't themselves stored; rounding could change text. The socket harness reported 187.2 on short CSV†, **not** what the installed service repeated. `S/live_ds41/08c4a71e/serve.sh` selects GIGA, not the D path in `BEST_DS41_ENV.sh`. `S/live_ds41/{README.md,logs/first_test.log}`: HTTP, 300 new tokens, prose **111.2**, CSV **111.8**, SQL **139.8**. First-token wait for 2,372 and 8,081 inputs 10.02/55.84 s cold vs 0.03/0.04 s cached, including cold heat pauses. Longest in that service test 8,081, not the million-token limit. `vegajet-ds41` frozen on 8080. I retains GIGA and source; D listed but current presence unconfirmed. Keep the external Engram distinction; overlays and SATA mini13/twin2 removed, not proof all test fixtures disappeared.

### 7 · All-expert DeepSeek: why `ds41-iq1m` ends on IQ1_S

**Dec 23–24.** The M plan targeted code and maths with a RAM tier and DFly2. Its ~46 raw reference was not 200. No RTX assist adopted. M verified then removed, **DSpark retained** (`W/deepseek-v4.1-flash-1214-gsq-rco-iq1m/{VERIFIED.before-removal,REMOVED.txt}`, `C/ai/ds41-drop-pruned.md`). S linked as `/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s`. In **D = `P/ds41-iq1m/`**, `iq1s/STATUS.md` and `iq1s/work/{card8.cmp,qualfast.log,score_*.log}`: new Q1_0 support, first 42.2 raw†, fast 46.2†. The eight sampled winning IDs agreed; the comparator explicitly calls this consistency with CPU noise, not release certification. **DERIVED check:** taking the reciprocal of mean `forward_us` over all 1,008 timed rows in `first.log` and `fast.log` gives 43.32 and 47.00, not the status figures. The timing window or overhead accounting differs; do not silently substitute one for the other. S minus M **+0.109 ± 0.007 nats** on 6,396 tokens†; not a free reduction. DSpark beat DFly2 in CPU scoring over 16 prompts (code 4.74 vs 4.35 tokens per six-row step, prose 2.62 vs 2.38). Two-bit draft experts lost to three-bit. A base-only head shortlist dropped hits; adding previous-token bias recovered them on the tested pair. Synthetic expert timings excluded the rest of the draft.

**Dec 24–26.** `D/{OVERNIGHT_REPORT,COMMON,DEAD_ENDS,HANDOFF-LOG-until-26dec}.md` and log register:

- Removing RAM experts looked inexpensive on some texts but moved chat KL from 0.58 to 0.71†. No-pruning rule kept the model intact. Cache-aware slots, full-line p8 scratch writes and row kernels beat the original layout. Dense duplicate `r64` saved 323 µs but displaced ~564 experts; worse drafted. Original p8 line writes lost 9–13% at five/six rows; whole-line correction changed 160/164 to 117/118 µs per layer. Early p8 screen timestamps needed a ×4 correction. Text-specific expert pinning didn't transfer.
- `csaquad` at one row gave relative L2 0.66 despite the simulator. `rgu` cost 26 µs; only three of fourteen dependent fusions helped. Lookahead failed because the cards didn't idle together. Sign-as-EXEC, large trit tables, lookup variants, alternate resident sets, adaptive confidence and copying prose were dropped or bounded. **SIMULATED** confidence length gain ≤0.08; copying repaired only 2/35 sampled wrong guesses†. Prompt-only 8-bit path and shortcut reached ~1,020 pp at 1,200; long run first stopped at heat, cooler retest passed default vs bundle. Owner retired pp. This is not exact 8-bit decode.
- `D/SCOREBOARD.md`, `clprefill/work/cards/score1{m,n}_stack.log`, `clrace3/work/cards/words1{m,mq}.log`: **constructed** million-position state (20,480-token page repeated 51 times plus a 12,288 tail). No natural million-token ingest. 191 timed output tokens per pass, means over time per token. Plain 68.4 long / 75.2 short. Drafted 81.9 / 84.9 inflated by loops: one long location repeated 67/70% of eight-word pieces and one short 22/27%. Corrected mixed **DERIVED** ~76/78. Papers 90.5 and 85.6; clean novel ~67.6, little benefit. A single novel pass in the log is 67.4, not the aggregate. Direct strict comparisons include `equal=40/192 FAIL` and `89/192 FAIL`: near-tie policy must not be reworded as unconditional ID equality.
- 140 vs 36 chat slots gave 86.6 vs 77.5 on a matched long pair but slowed message reading to 320–328 from 547–603; not the default. **SIMULATED** repairing half the wrong draft words only gave 92.7. Owner stopped training before fit; recordings are not trained weights. 92-slot merge and second clean novel spot not timed. `D/HANDOFF.md`, `D/main/src` git `42f812a1` (`core/offload/ram_engine.hpp`, `tools/iq_chat_run.hpp`), `D/park/run.sh`: parked staging, not main. Scoreboard is from earlier dec3b with equivalent settings, not a new timing of the final commit.

### 8 · Qwen4: server versus long-context test program

**Dec 4, upstream first.** `L/docs/system/qwen4-setup-2026-12-04.md` and `W/qwen4-smoke-{6,8,9}.log`: llama.cpp `a4e5552db`, Q8_K_XL 256K allocation, one sequence 43.8 on two cards, 46.6 on three. MTP2 helped one (53.7), but four-stream aggregate collapsed 91.7→26.2. The million-token reservation worked at 45.9 on a short test with microbatch 128. At 512 the host attention mask hit user-pointer restore livelock. An apparent NaN scale at block 18 was not on disk: hashes and reread after eviction cleared it, cause of cache corruption unknown. Native first version did 26.7†, layer split and host hops; batched verification `297fef3` reached 38.7–47.1 with K=1, deeper often worse.

**Dec 4–12.** Q8 native fused hyper-connections and MoE, doorbell and host word table: TP2 85–87 raw / 112 with one draft, TP3 85–89 / 114–116†. Eight workgroups per head broke output; fixed depth two lost; persistent replay 67 vs 87. The early sequential verifier only replayed guesses. DFly2 conditioning was not a plug-in Qwen conversion. T00:67–71; `F/vj-native-dfly2/qwen4-drafter-handoff.md`; `P/qwen4-race/COMMON.md` updates 1–3. Universal Q4 raw 99.6–104.1; opt-in first speculative paths 64.6/52.0; straight verification 167.04 with mean accept 0.88; pp512 924.5. U qualification scorecard, git `1658cb2`. `W/qwen4-swarm-1.log` is the older three-worker comparison: six streams 39.9–50.6 each and 203.2 total, not a TP3 fused result.

**Dec 22–23, Q = `P/qwen4-race/`.** First fused run 91 raw. Pending MTP data were overwritten between rounds; two banks and `pend_after()` fixed the nondeterministic text (`Q/COMMON.md` updates 20–21, `fused/src/tools/q4/q4_runtime.hpp:561`). Host table mixing, stream kernels, verification rows and batch tails were profiled separately. Striping hc_up cut 213→199; packed slots sped Down but slowed Up more (raw 201→199). Router fold and conv variants were neutral. Batched HC raised pp512/2048 1167/1082→1211/1118. Tail changes gave **1,028 total** across 24 short chats, not per-chat. Split selection took the raw 2,700-token step 6.52→5.39 ms. Compact draft head cut 0.553→0.346 ms per guess. Seven short texts reached ~310, raw ~212; the 1,100-token case reached 368 and copied-code runs ~595, not interchangeable with ordinary text (`C/ai/qwen4-race.md`). See updates 57–70; `ar_stripe` CPU-only. Installed `vegajet-qwen4` on 8090: Dec 23 engine, up to eight chats, 32,768 configured. Dec 26 replaced original weights with **ablit** (78 replacement tensors, Dec 7 MTP kept). `Q/swarm/log/ablit_live.log` shows 303.1, 309.8, 252.5, 293.9 on four solo requests. Q/HANDOFF.md supersedes I's older weight entries. No long swarm code in this installation.

**Dec 25, a false hardware diagnosis.** `Q/swarm/TRIALS.md` §§21–30, `swarm/{auditrun,fixed}.sh`, `swarm/log/{au,fx_full,fx_split,r120b}.log`, `swarm-attn/tools/q4/q4_runtime.hpp:1150–1158` and commits `1b24f71a`/`f65f5f14`: packed exchange for >8 rows left untagged FP16 values in the tagged path's cells. On shrinking to eight rows stale bits could pass as the awaited tag. Equal-shape twin tests missed transitions. Separate cells: zero odd rows among 36,313 + 35,712 previously seen rows; re-sharing reproduced 803 and 104. First corrected split-cache 30-chat runs ~32 each active, ~14 wall. Neither drafts nor failing cards explained this corruption.

**Dec 26–27, TP3 ablit at ~118K per chat.** `Q/HANDOFF.md`, `swarm/TRIALS.md`, `swarm/log/cert{1,2}.log`, `swarm-attn/tools/q4/{q4_rows.hpp,q4_runtime.hpp:939,1511}`. Keep row ownership, ten-row tiles, single-launch drafted linear state, wide expert window and private word table. Warm, no disk reads; rates below per chat excluding cooling except last column.

| Chats × rows including target | Exact | Turbo | Qualification |
|---|---:|---:|---|
| 1×4 | 301.7 | — | 271.4 wall in cert1; old build 306.2 active |
| 4×4 | 160.4 | 143.8 / 160.5 | Short runs sensitive to text |
| 8×2 | 107.5 | 111.9 | Exact with suffix 111.8 active, 57.5 wall |
| 16×2 | 82.1 | 86.9 | Below 105 goal |
| 20×2 | 70.2 | 74.4 | Below 80 goal |
| 30×2 | 52.6 | 55.8 | Exact slowest 46.6 |
| 30×1 | 51.7 | 54.9 | Short; exact goal 70 not met |
| 30×1, 60 s | 48.1 | 51.4 | **23.8 / 25.9 wall**, totals 714.6 / 777.4 |

Exact cert1 compared 106,992 tokens with no run differing. Turbo halves state precision and reads 512/2,048 attention tokens; cert2 reports 233 differing runs. Small task checks didn't show material loss, not an equality proof. Chats drifted apart, raising expert diversity and step time; cooling was a separate wall penalty. Earlier lower-clock sustained tests sometimes beat higher clocks including pauses.

**Rejected** (`Q/lanes/DEAD_ENDS.md`, git `59813a25` → `948b5dae` → removal `38925aad`): skipping 22 expert layers reached 73 each but fresh-text next-token accuracy fell **66.0→52.7%**. The old in-context test could copy its answers. Keeping fewer experts also lost code lines. Scanning every other step changed results for negligible savings; borrowing selections had too little overlap. Eight-bit wire shortened transmission but added packing, 21.91→22.09 ms and 74 changed answers. An index DPP bundle hid dependencies from the compiler. Expert front, early exchange, one-read router, loop/tile permutations, chat ownership, KV-head split, deeper drafts at 16/20, scan-ahead and refit planner were slower, inexact or below threshold. Older forecasts affected by the early-ending-wave simulator bug are **not** conclusive rejections. MFlashKV was unnecessary for fit; StrideKV, IndexCache, coarse-32 and HorizonKV closed; DFlash2 on hold. Exact SSD park/restore was a separate capability, not timed in cert1.

### 9 · Nano and Glimmer: why one shipped locally and the other did not

**Mistral 5 Nano, Dec 21–22.** `C/ai/m5n-port.md`, `F/m5n/{HANDOFF,COMMON,LEARNINGS}.md`, `release/src` git `f2bb092f`, `release/work/live/{live.txt,one.jsonl,limit.txt,nano.txt}`. Partial official download deleted; retained own Q8_0 + MXFP4 conversion with MTP at `I:mistral/nemochonk-nano-95b-q8-mxfp4`; scratch synth and twin tests separate. Merged per-stage launches took a 40-block run 143→176; fewer W2 column chunks helped. Moving quantization into write_mix slowed exchange 15.35→18.78 µs. Splitting Down, overlap and exact five/seven-row products returned little. A peer poll disappeared under optimization: `tests/m5n_fast_emu/poll_check.py` checks the machine code. A CPU emulation match alone could not catch it.

- r7, 14 real greedy prompts **214.3 → 272.3** mean. Four chats raw 513 total / 147 active each, MTP 548 / 154, eight raw 721 / 103. Active-lane mean is not total divided by configured slots. r7 pp 1,151/1,129/1,095 at 600/2,581/8,000. r4 cache 8K known 31 ms vs 7.3 s cold (`promptcache/work/chk_real.log`); not a fresh r7 real-cache test. `nano serve` port 8137, greedy, no streaming, 8,192 per chat, up to four MTP.
- First guess correct ~59%, checks grew ~4.7→7.3 ms over one to four rows. Low-rank head approximation lost too much information; real trees up to 16 nodes achieved 122–148, below raw. **SIMULATED** perfect-filter chain at measured costs ~1.57×, ~1.67× also making guesses free. Tree replay was smaller and sampled fewer texts. No 2× result or impossibility proof. Twelve-layer V3 and fix 1.685/1.686 vs 1.616 ms and changed text; unfinished variant never built. Retraining declined. Compiler checks passed; the sealed speed prover had a DeepSeek baseline only. A refusal is not a Nano speed proof.

**Muse Glimmer 1.5, Dec 22.** `F/glimmer15/HANDOFF.md`, `engine/src/docs/models/GLIMMER15_{RESULTS,RETIRED}.md`, `C/ai/glimmer15-port.md`. Official dense INT4 plus INT4 DFlash-2. TP3 with sharded INT8 residual exchange vs pipeline. Short raw improved 71→78. DFlash block 8 reached 220 solo, block 12 only 185.9; four sessions 67.9–70 each. Thirty-two raw sessions 18.1 each TP3 vs 20.4 pipeline. pp2048 501 vs 700. All sessions ran, but not at target speed.

Four sessions × eight rows took 70–73 ms to produce ~five tokens each; 200 each needs **~25 ms DERIVED**. Exchange grew 2.4→10.7 ms; 32-row product 144 vs 104 µs for two smaller launches. Global attention was an **estimate** only; the 250K kernel exceeded the 64-register gate and never ran. Early unguarded run reached 90°C junction and tripped; later builds paused. Small CPU comparison and greedy agreement passed, full-length CPU validation unfinished. Owner retired and deleted weights. Code remains, not a runnable checkpoint.

### 10 · Hy4.1 Flash, including the Dec 27 branch after the main handoff

**H = `P/hy41-flash/`**, `HANDOFF.md`, `RAW-RACE.md`, `COMMON.md`, `CLIMB.md`, `SPRINT-1226.md`, `CARD-LOG.tsv`, `LEARNED.tsv`. Not old Hy4. I and W show XyloLabs IQ3_S part 1, projector, separate n-gram part on SK hynix, DFly2.1 and Q8 draft images, half Engram and overlay experiments. Presence of an image is not acceptance. Early `draft/whole1` invalid pointers on two cards preceded a reset and freeze. A later startup fault before kernel execution was a different class. Host address validation had to cover each rank's own allocations and failure exits.

**Dec 25–26.** Raw reached 147–149 short, 143.1 from position 1,200. **DERIVED** ~151 under the team's exact-path assumptions vs goal 250. Seven kernel forms predicted −201 µs together, measured ~−13 (`climb22/31`); revised score fit those observations, not an independent validation. `draft2/work/cards/climb91.log`: `@walk8`, code 217.7, English 194.9, German 177.6, tool 207.2. Later stock `base12a/cut5` gave 148.8 plain and 278.9 copy-edit. Different texts are not repeats.

- The 64-row prefill discrepancy traced to three near-tie expert choices. Forcing them cut largest logit error 1.235→0.0022. A pass still missed deliberately planted errors, so the quality test had to change. v13/14 altered sums. Keeping 64-row piece lengths enabled a different 128-row path. The progression from 32 rows ~208 through sites, same8, attention and smaller launches reached 469.3 (way 26), then way 31 **541.4 steady**. `plain/work/cards/rows128all1920a.log` distinguishes 544.3 GPU, 541.1 overall wall and steady time; `rows-ends31a`, `rows-short31a` checked tails. See `RAW-RACE.md:247–270,836–951` and `C/ai/hy41-agent-orders.md`.
- Page fault on `merged-long-a`: `b152617e` clears the reader's own buffers before upload and tests dirty initial memory (`tests/hy41_junk.hpp`, `tools/hy41_engine.cpp`). `prefill/work/cards/merged-long-b.log`: switching layouts twice included, 1,000 inputs 3,438→2,548 ms and 1,900 inputs 6,598→4,527 ms (392/420 pp). Equal caches against way 26 and equal drafted vs plain from those caches, **not** same words as groups of four. Longer experimental 2,112/4,096 reached 520/425 pp† but next token 8482 vs 50459 on release one-row decode. Cause unknown; two-prompt junk check also failed. Default separate builds and merged test program are not a service.
- W4 dense KL up to 0.090; top-10 experts saved only 30–45 µs per ~6,720 with KL up to 0.078. Eight drafts as two lists were exact but 246.0 vs 279.3 copy-edit. **SIMULATED** first INT8 product 1.0008×, not evidence against every later INT8 reader. 256 rows, overlap, router spacing and a one-launch expert path never supplied the missing step change. Owner parked the stock sprint.

**Dec 27, Unbound.** `H/HANDOFF.md:1–24` supersedes the earlier draft in `H/unbound/work/`. See `H/unbound/work/{LOOP.tsv,cards/{u2kl,b-80,i8a,i8ref,plain1,m1,needle2,needle3}.log}`; `W/hy4.1-flash-unbound-q8-overlay/overlay.bin`. Final handoff and `i8a.log:16` record 339 Q8 replacement tensors over IQ3_S. Measured against stock 440/480 top words, mean KL 0.051. Confidence 0.80→0.40, five geometric means 208.2/207.7/205.3/203.7/202.8. Modified mode 26 vs 32 code 203.5/203.3, tool 219.8/219.9. Mode 32 1,900 inputs in 4,188.7 ms including switches (**454 pp DERIVED**), but first token differed (1190 vs 2353, mode 26 took 4,513.5 ms). No equality claim across weights or modes. Older core with repeated cache at 1M: 33.537 ms/token (**29.8 DERIVED**), not verified long-context retrieval.

**Final decision, 02:20:** `H/current/unbound` links to `F/hy41/merged/v1-unbound`; its `RUN.txt` pins mode 26, confidence 0.80 and 2,048 tokens. **Mode 32 rejected.** Short CPU check KL 0.00119†, but on stock weights, final 96 positions at 1,900 input, `F/hy41/unbound/cpu/xlong.log:7` records mean 0.17875, median 0.004738, worst 14.6135 and 93/96 winning words, failing 0.015 and 97% gates. Excluding the worst still gives ~0.027 **DERIVED**. Ignore the empty card-reference comparison in this CPU test. T4 INT8 exchange variants missed or barely cleared the short gate without layer 0; not built. `H/LEARNED.tsv:266–267`.

Needle at 7,630: memory stop at 1,774; time cap near 7,530; third run rc 97 startup fault before inference (`output.weight` upload failed). **No result.** The final handoff records blocks lifted, underlying cause unknown, fourth attempt skipped and launcher itself not tested on cards. The components were run separately. No claim about subsequent MRI jobs.

### 11 · Archives, smaller models and speech

- **Kolibri 1.1 Q4_K_M**: Dec 4 storage audit, I and Dec 26 transcript `92fa0825…` show a complete marker and GGUF on Hitachi; second archive reported. Not evidence of measured decoding. **GLM-5.2 Colibri INT4 with INT8 MTP** was stalled staging, not Kolibri. **GLM-5.3 Flash UD-Q2K-XL** was a later visible four-file `glm5-next` set, first shard metadata only. Alias and adapter tests (`4fc2d14`, `32d3502`) don't show full parity. Later full-set location unknown. T00:122–130 and `L/docs/system/{storage-audit-2026-12-04,BIG-MODELS-PLAN-2026-12-04}.md`.
- **Speech**: `C/-home-user/c3e94fc6…` Dec 9 records Faster Whisper / CTranslate2, RTX 3070, Large V3 Turbo, VAD and beam 5. About two minutes reported†; no defensible audio-duration-normalized rate. I lists Turbo CT2 on INTENSO, Large V3 and Turbo in `W/hf-cache`; separate Parakeet and Silero VAD under Hex, reported running Dec 27 (`C/-srv-ai/00cc9d4d…`). No independent WER or latency comparison found. Do not attribute Turbo's run to full Large V3.

## Lessons across models

1. **Ask what the GPU actually ran.** Flint's launcher selected the old binary; Ling's mock read arguments the device did not; ERNIE's corrected source didn't change the observed output. An artifact hash, dispatched symbol and matched output are stronger evidence than a flag or successful build.
2. **Measure occupied depth and fresh work.** A reservation, a repeated cache, a real long prompt and a retrieval answer are four different tests. Flash-Next passed capacity without a valid needle; DeepSeek S loops inflated acceptance; Hy4.1's later million-position test wasn't a retrieval pass.
3. **Record acceptance, not only peak speed.** Qwen4 copy-friendly quality tests missed damage, Ornith Hybrid copied repeated code, and Glimmer's solo draft rate didn't scale. Compare active rates, cooling-inclusive wall, slowest chat, cold pp and cached first-token latency separately.
4. **Preserve negative controls.** Disable instrumentation that serializes streams; alternate reference and candidate in one load; vary row counts across steps; use dirty buffers and planted errors. Check whether a purported fix restores the original failure when reversed.
5. **Account for the whole critical path.** A smaller draft can free experts; a larger expert cache can slow prompt reading. Fewer launches, fewer wire bytes and a faster isolated kernel can all lose after occupancy, synchronization and host waits. Keep simulated ceilings separate from witnessed performance.
6. **Inventory is a dated claim.** The M directory remains after M was removed, D settings outlived their role, a retirement request did not make a read-only disk writable, and memory notes conflict on a deleted archive. None of these records authorizes changing a file or restarting a parked engine.

### Early run audit · before the main manifest index

`L/results/*.bench.json`: 63 regular files at the top level, of which 41 parsed as complete JSON arrays. **DERIVED cross-check:** all 115 parsed rows had a mean of `samples_ts` within 0.01 of `avg_ts`. This checks arithmetic, not fairness or stability. 113 rows identify Flash-Next Q2_0; two identify Ornith-35B `Abliterated-TIEL_Calibrated-MTPv2-21G-ICE`, despite the `flash-` file prefix. The other 22 files were incomplete, empty, usage text or otherwise not complete JSON; do not turn them into zero-speed runs. Below, timestamps select `flash-20261108-HHMMSS-*.bench.json` unless otherwise noted. Numbers are **MEASURED** diagnostics (normally pp512/tg128), not production acceptance. Compare B:68–437 and L/FINDINGS.md §§Flash-Next audit and depth scaling.

| Times / controls | What the raw rows show |
|---|---|
| 113703 / 113842 / 113930; 114937 / 115026 / 122200 | At 4K depth 20 layers 8.91, 40 layers 17.26, expert split 25.56, mixed four/two CPU expert layers 29.19/30.42; 150 W arm 29.57. |
| 124030 | Ornith at 100 W, 4K depth, pp8192/tg1024 735.37/74.15, not the earlier burst. |
| 130224 / 130330 / `furnace-container-n10-d4k` / 135136 | Host Furnace 15.22, upstream 25.81, container Furnace 15.26; all experts on CPU 15.16 in its own run. |
| 135241 / 135307 / 135402 / 135531 | Mixed depth 0/8K/16K/32K: pp 274.62/244.57/240.26/209.14, decode 30.05/28.98/28.32/25.87. |
| 135837 / 141443 / 142210 / 142316 / 142342 | 100 W zero-depth 28.65; no KV offload 9.61; 40:8 split 29.18; eight/ten CPU-MoE layers 26.85/25.98. |
| 142420 / 142447 / 142513 / 142622 / 142718 | CPU output 22.41, token embeddings 29.02, both 22.74, CUDA experts 29.58, anchored output 24.88. Don't infer placement solely from regex flags. |
| 142907 / 142932 / 142958 / 143023 / 150203 / 150255 | 150/100 W pairs 30.29/29.12 and 30.44/29.10; profile and burst rows 28.81/29.54. No proportional gain from power. |
| 151637 / 151825 / 152157 / 152439 / 154118 | Load-none 27.62/27.83, 12 threads 27.98/27.44, 24 threads 27.46/19.33, fan ramp 27.65/27.47, two-state fans 27.76/27.71. |
| 155430 / 155649 / 155812 / 160109 | High performance mode 27.04–27.49; burst retry 27.18–27.59; higher-cap series 26.66–27.01; ncmoe3 26.88–28.44. |
| Nov 9 123957 | Isolated tg64 at 4K 22.04; power caveat above. |
| No complete JSON | Nov 8: 114737, 123019, 123049, 123559, 135120, 135920, 135947, 141554, 142236, 142301, 142306, 142656, 150329, 150503, 151945, 155312, 155616, 161509. Nov 9: 123233, 123412, 123501, 123646. |

## Coverage and limits

The register below reconciles the complete saved November index with its manifests and indexes both late-December card ledgers, including nonzero exits. Return codes and path counts are not unique experiments: DS `noram/N1` and `clprefill/qual5b`, and Hy4.1 `prefill/v10-b64-codetool` reuse log names. For DS, 32 entries lack a regular file under the no-link evidence rule; no attempt was made to follow redirected log trees. The Nano means were recomputed from the first 14 rows of `release/work/live/live.txt`; the DeepSeek S long and short spot rates from mean `ms/token` in `score1m_stack`, `score1n_stack`, `scoresh_stack`; the Qwen4 60-second values from the actual `RESULT` wall and no-pause fields. It is not a complete export of all session transcripts or a reconstruction of jobs whose results disappeared. The Windows period, Nov 18–24, old archives, some short-lived native branches and exact timing conditions for unpaired historical claims remain incomplete. The sources sometimes repeat the same log or disagree; independent confirmation is **not** available for every number. Rates from other machines, forecasts dressed as results, passwords, user texts and raw private prompts are intentionally excluded. There was no new hardware validation.

## Evidence register · attempts, not wins

DERIVED from saved records, not new benchmarks. Expand a section or search for the attempt name. Source line numbers refer to the snapshot. Codes describe the recorder, **not** answer quality; failed, dry, interrupted, duplicate, diagnostic and unscored attempts are retained. The register deliberately omits commands, conversations, generated answers and private cache contents.

<details>
<summary>November · 336 manifest-backed attempts</summary>

[RUNS.md]($HOME/local-ai/results/RUNS.md) line : ID : manifest status. Each ID resolves to `L/results/runs/ID/manifest.json` (purpose, configuration, result, verdict). 223 done, 77 failed, 18 aborted, 11 running, 7 tripped. ID and status checked against JSON; status differences at index lines: none. “Running” is a stale recorded state. 65 rows also show a selected MEASURED field that matched the index literally, not necessarily a qualified result; read its verdict. Other rows are not zero.

```text
9 20261109T1304Z-a74857-dec-iso-d0 done decode_tps=22.301
10 20261109T1304Z-a74857-dec-iso-d32k aborted
11 20261109T1308Z-a74857-iso-d0-v2 failed
12 20261109T1309Z-a74857-iso-d0-long done decode_tps=21.901
13 20261109T1309Z-a74857-iso-d0-v3 done decode_tps=22.084
14 20261109T1345Z-d476e7-t2-dot4-disasm done
15 20261109T1345Z-d476e7-t3-ntfsd-cold done decode_tps_r1_p1=42.7
16 20261109T1348Z-d476e7-t3-ext4-cold done decode_tps_r1_p1=44.0
17 20261109T1351Z-d476e7-t3-ntfsd-4k done decode_tps_r1_p1=30.7
18 20261109T1352Z-d476e7-t3-ext4-4k done decode_tps_r1_p1=51.3
19 20261109T1354Z-d476e7-t3-ram-4k failed decode_tps_r1_p1=18.1
20 20261109T1355Z-d476e7-t3-ntfsd-4k done decode_tps_r1_p1=5.4
21 20261109T1358Z-d476e7-t7-spec0-4k failed
22 20261109T1358Z-d476e7-t7-spec1-4k failed
23 20261109T1358Z-d476e7-t7-spec2-4k done decode_tps_r1_p1=5.3
24 20261109T1400Z-d476e7-t7-spec3-4k aborted
25 20261109T1402Z-d476e7-t4-bwm3 done
26 20261109T1402Z-d476e7-t4-bwm4 done
27 20261109T1403Z-d476e7-t1-fmt-canonical failed
28 20261109T1404Z-d476e7-t1-fmt-canonical done
29 20261109T1405Z-d476e7-t1-fmt-canonical failed
30 20261109T1406Z-d476e7-t1-fmt-canonical done
31 20261109T1408Z-d476e7-t5-q3k-repack0 done
32 20261109T1408Z-d476e7-t5-q3k-repack1 done
33 20261109T1409Z-d476e7-t5-iq3xxs-repack0 done
34 20261109T1409Z-d476e7-t5-iq3xxs-repack1 done
35 20261109T1410Z-d476e7-t5-iq3xxs-repack0 done
36 20261109T1410Z-d476e7-t5-iq3xxs-repack1 done
37 20261109T1410Z-d476e7-t5-q3k-repack0 done
38 20261109T1410Z-d476e7-t5-q3k-repack1 done
39 20261109T1410Z-d476e7-t5-q3k-trace done
40 20261109T1412Z-d476e7-t5-buft-iq3_xxs-off done
41 20261109T1412Z-d476e7-t5-buft-iq3_xxs-on failed
42 20261109T1413Z-d476e7-t5-buft-iq3_xxs-off done
43 20261109T1413Z-d476e7-t5-buft-iq3_xxs-on failed
44 20261109T1413Z-d476e7-t5-buft-q3_k-off done
45 20261109T1413Z-d476e7-t5-buft-q3_k-on failed
46 20261109T1413Z-d476e7-t5-buft-q4_0-off aborted
47 20261109T1413Z-d476e7-t5-buft-q6_k-off done
48 20261109T1413Z-d476e7-t5-buft-q6_k-on failed
49 20261109T1418Z-d476e7-t4-profiled-decode done
50 20261109T1421Z-d476e7-t8-prompf16-4k done decode_tps_r1_p1=7.7
51 20261109T1423Z-d476e7-t4-profiled-host done
52 20261109T1427Z-d476e7-t3-ram-b failed
53 20261109T1428Z-d476e7-t6-mmap done decode_tps_r1_p1=10.4
54 20261109T1429Z-d476e7-t6-norowcache done decode_tps_r1_p1=18.4
55 20261109T1431Z-d476e7-t7-spec0 failed
56 20261109T1431Z-d476e7-t7-spec1 failed
57 20261109T1431Z-d476e7-t7-spec3 done decode_tps_r1_p1=54.2
58 20261109T1433Z-d476e7-t7-32k-spec4 done decode_tps_r1_p1=48.8
59 20261109T1436Z-d476e7-t7-32k-spec3 done decode_tps_r1_p1=49.2
60 20261109T1438Z-d476e7-t7-32k-spec2 done decode_tps_r1_p1=37.4
61 20261109T1444Z-d476e7-t9-mtpq4-4k done decode_tps_r1_p1=14.0
62 20261109T1446Z-d476e7-t10-lookup5-4k done decode_tps_r1_p1=52.6
63 20261109T1452Z-ornith-loop-1109-trace-tests done
64 20261109T1454Z-ornith-loop-1109-gate-tests done
65 20261109T1457Z-ornith-loop-1109-launcher-tests done
66 20261109T1500Z-ornith-loop-1109-tokenizer done
67 20261109T1504Z-ornith-loop-1109-wrapper-count done
68 20261109T1506Z-ornith-loop-1109-iq-build done
69 20261109T1507Z-ornith-loop-1109-real-cpu-parity done
70 20261109T1509Z-ornith-loop-1109-verify-build done
71 20261109T1510Z-ornith-loop-1109-cpu-prep-tests done
72 20261109T1511Z-ornith-loop-1109-gpu-expert-parity done
73 20261109T1513Z-ornith-loop-1109-model-smoke aborted
74 20261109T1516Z-ornith-loop-1109-model-pack done
75 20261109T1521Z-ornith-loop-1109-packed-64k aborted
76 20261109T1525Z-ornith-loop-1109-memory-auth-tests done
77 20261109T1526Z-ornith-loop-1109-packed-auth-64k failed
78 20261109T1528Z-ornith-loop-1109-port-test done
79 20261109T1529Z-ornith-loop-1109-packed-auth2-64k aborted
80 20261109T1532Z-ornith-loop-1109-stream-forward-test done
81 20261109T1533Z-ornith-loop-1109-packed-stream-64k aborted
82 20261109T1546Z-ornith-loop-1109-dpm-readback done
83 20261109T1547Z-ornith-loop-1109-borrow-tests done
84 20261109T1548Z-ornith-loop-1109-failclosed-tests done
85 20261109T1549Z-ornith-loop-1109-packed-high-64k tripped
86 20261109T1602Z-ornith-loop-1109-borrow-build done
87 20261109T1603Z-ornith-loop-1109-fp16-build done
88 20261109T1605Z-ornith-loop-1109-cgroup-build done
89 20261109T1606Z-ornith-loop-1109-clock-capture done
90 20261109T1607Z-ornith-loop-1109-memory-regressions done
91 20261109T1641Z-decodetests-cleanup done
92 20261109T1641Z-decodetests-dtime-qmask done
93 20261109T1642Z-decodetests-cleanup2 done
94 20261109T1642Z-decodetests-clock-cli done
95 20261109T1646Z-decodetests-cleanup-term done
96 20261109T1717Z-7b972e-clock-diagnostic tripped
97 20261109T1742Z-7b972e-profile-peak tripped
98 20261109T1830Z-7b972e-exact1-parity done
99 20261109T1831Z-7b972e-framework-corpus failed
100 20261109T1832Z-7b972e-framework-corpus done
101 20261109T1840Z-7b972e-decode-build done
102 20261109T2108Z-c801e5-blower-100w failed
103 20261109T2110Z-c801e5-blower-100w done
104 20261109T2150Z-c801e5-fault-stop failed
105 20261109T2151Z-c801e5-approved-200w done
106 20261109T2154Z-c801e5-endpoint-200w done
107 20261109T2200Z-c801e5-endpoint-130w done
108 20261109T2210Z-c801e5-backend-stability tripped
109 20261109T2214Z-c801e5-progress-stability running
110 20261109T2230Z-c801e5-fan4-smoke done
111 20261111T2010Z-203a98-thermal-background failed
112 20261111T2015Z-203a98-thermal-200w tripped
113 20261111T2017Z-203a98-thermal-200w-85c tripped
114 20261111T2020Z-203a98-thermal-150w done
115 20261111T2054Z-203a98-clock125w done
116 20261111T2108Z-203a98-w15-a done
117 20261111T2116Z-203a98-w11-a done
118 20261111T2123Z-203a98-active-drive done
119 20261111T2126Z-203a98-w8-a failed
120 20261111T2131Z-203a98-w12-b done
121 20261111T2131Z-203a98-w8-b done
122 20261111T2132Z-203a98-opt-adapt4 done
123 20261111T2132Z-203a98-opt-baseline done
124 20261111T2132Z-203a98-opt-batch2 failed
125 20261111T2132Z-203a98-opt-kv-q4 done
126 20261111T2132Z-203a98-opt-lookup-chain2 done
127 20261111T2132Z-203a98-opt-lookup-max6 done
128 20261111T2132Z-203a98-opt-prefill8192 done
129 20261111T2132Z-203a98-opt-reduce12 done
130 20261111T2132Z-203a98-opt-swizzle done
131 20261111T2145Z-203a98-cacheoff-soak failed
132 20261111T2148Z-203a98-follow-baseline done
133 20261111T2148Z-203a98-follow-gr-split done
134 20261111T2148Z-203a98-follow-kv-q4 done
135 20261111T2155Z-203a98-clock-progress failed
136 20261111T2159Z-203a98-dpm-lock failed
137 20261111T2204Z-203a98-bf16-clock failed
138 20261111T2210Z-203a98-clock-stack failed
139 20261111T2215Z-203a98-inline-issuer failed
140 20261111T2219Z-203a98-clock-symbols failed
141 20261111T2229Z-203a98-approved200w-r1 failed
142 20261112T0003Z-d89da8-smu-idle done
143 20261112T0018Z-d89da8-smu150w done
144 20261112T0037Z-d89da8-global done
145 20261112T0104Z-427498-fullblower done
146 20261112T0130Z-427498-quiet-vrmem160 aborted
147 20261112T0158Z-1371ca-quiet-vrhot-off done
148 20261112T0214Z-1371ca-quiet-vrhot-off-vrmem135 done
149 20261112T0234Z-427498-quiet-vrmem160-r2 failed
150 20261112T0300Z-427498-idle-limit85-probe aborted
151 20261113T0122Z-80346f-dsv41-unit-ds4_gguf_test failed
152 20261113T0122Z-80346f-dsv41-unit-ds4_iq_test done
153 20261113T0122Z-80346f-dsv41-unit-ds4_route_guard_test done
154 20261113T0138Z-80346f-dsv41-fmtbench-experts done
155 20261113T0146Z-80346f-dsv41-smoke-c1 done decode_tps=24.69
156 20261113T0151Z-80346f-dsv41-smoke-c1-dspark done decode_tps=38.22
157 20261113T0157Z-80346f-dsv41-smoke-c1-dspark-nodraft done decode_tps=20.88
158 20261113T0209Z-80346f-dsv41-logits-greedy-c1 done
159 20261113T0209Z-80346f-dsv41-logits-tf-c1 done
160 20261113T0219Z-80346f-dsv41-bench-c64k-n256-off-r1 done decode_tps=22.09
161 20261113T0219Z-80346f-dsv41-bench-c64k-n256-off-r2 done decode_tps=22.16
162 20261113T0219Z-80346f-dsv41-bench-c64k-n256-off-r3 done decode_tps=22.14
163 20261113T0301Z-80346f-dsv41-bench-c64k-n256-dspark-r1 done decode_tps=31.33
164 20261113T0301Z-80346f-dsv41-bench-c64k-n256-dspark-r2 done decode_tps=33.35
165 20261113T0301Z-80346f-dsv41-bench-c64k-n256-dspark-r3 done decode_tps=34.05
166 20261113T0330Z-80346f-dsv41-bench-c64k-n256-pin-on-a-r1 running
167 20261113T0723Z-80346f-dsv41-bench-c64k-n256-pin-on-a-r1 done decode_tps=29.36
168 20261113T0732Z-80346f-dsv41-bench-c64k-n256-pin-on-b-r1 done decode_tps=29.43
169 20261113T0741Z-80346f-dsv41-bench-c64k-n256-pin-nodraft-r1 done decode_tps=16.83
170 20261113T0750Z-80346f-dsv41-smoke-c64k-dq2k failed
171 20261113T0752Z-80346f-dsv41-smoke-c1-ab-q8 done
172 20261113T0754Z-80346f-dsv41-smoke-c1-ab-dq2k done
173 20261113T0756Z-80346f-dsv41-smoke-c1-ab-diq3 done
174 20261113T0816Z-80346f-dsv41-bench-c64k-n256-pin-150w-r1 done decode_tps=32.27
175 20261113T0824Z-80346f-dsv41-bench-c64k-n256-pin-chunk4096-r1 done
176 20261113T0832Z-80346f-dsv41-bench-c64k-n256-pin-chunk2048-r1 done
177 20261113T0844Z-80346f-dsv41-bench-c64k-n32-pin-prof-r1 failed
178 20261113T0855Z-80346f-dsv41-bench-c64k-n256-pin-gpu10-r1 done
179 20261113T0905Z-80346f-dsv41-bench-c64k-n256-pin-copypin-r1 done
180 20261113T0916Z-80346f-dsv41-bench-c64k-n256-pin-diq3-on-r1 done decode_tps=35.24
181 20261113T0923Z-80346f-dsv41-bench-c64k-n256-pin-diq3-nodraft-r1 failed
182 20261113T0927Z-80346f-dsv41-bench-c4k-n256-dec-base-r1 done
183 20261113T0929Z-80346f-dsv41-bench-c4k-n256-dec-integ-r1 done
184 20261113T0931Z-80346f-dsv41-bench-c4k-n256-dec-graph-r1 failed
185 20261113T0935Z-80346f-dsv41-bench-c4k-n256-dec-g2-r1 done
186 20261113T0936Z-80346f-dsv41-bench-c4k-n256-dec-g1-r1 failed
187 20261113T0939Z-80346f-dsv41-bench-c4k-n256-dec-all-r1 done
188 20261113T0941Z-80346f-dsv41-bench-c4k-n256-dec-chunk1024-r1 done
189 20261113T0943Z-80346f-dsv41-bench-c4k-n256-dec-chunk512-r1 done
190 20261113T0944Z-80346f-dsv41-bench-c4k-n256-dec-graph-r1 done
191 20261113T0947Z-80346f-dsv41-bench-c4k-n256-dec-cache-r1 done
192 20261113T0948Z-80346f-dsv41-bench-c4k-n256-dec-la2-r1 done
193 20261113T0955Z-80346f-dsv41-bench-c64k-n256-8122db-integ-pin-r1 done decode_tps=34.55
194 20261113T1002Z-80346f-dsv41-bench-c64k-n256-8122db-integ-cache-r1 done decode_tps=33.64
195 20261113T1010Z-80346f-dsv41-bench-c4k-n256-8122db-cache-chunk1024-r1 failed
196 20261113T1107Z-8122db-memory-control48 failed
197 20261113T1108Z-8122db-memory-control48-r2 failed
198 20261113T1113Z-8122db-memory-control48-r3 failed
199 20261113T1245Z-8122db-dsv41-bench-c4k-n256-offline-flagoff-r1 done decode_tps=30.44
200 20261113T1255Z-8122db-dsv41-bench-c4k-n256-fc-base-r1 done decode_tps=30.04
201 20261113T1258Z-8122db-dsv41-bench-c64k-n256-fc-global-r1 done decode_tps=35.84
202 20261113T1321Z-8122db-local-dsv41 done
203 20261113T1422Z-8122db-dsv41-full-context failed
204 20261113T1446Z-8122db-memory-control48-tmpfix done
205 20261113T1447Z-8122db-memory-suspect45-tmpfix done
206 20261113T1452Z-8122db-memory-wide45 failed
207 20261113T1452Z-8122db-memory-wide48 done
208 20261113T1511Z-8122db-full1m-user-accepted-ce failed
209 20261113T1521Z-8122db-full1m-omp-mcp done
210 20261113T2211Z-1a373e-flash-omp done decode_tps=42.0
211 20261113T2215Z-1a373e-flash-matched tripped omp_decode_tps=42.1
212 20261113T2241Z-ce818f-flash-recovery failed
213 20261113T2250Z-ce818f-flash-approved-policy done decode_tps=41.6
214 20261113T2253Z-ce818f-ornith-full-policy failed
215 20261113T2304Z-ce818f-ornith-health done
216 20261113T2307Z-ce818f-ornith-long-api failed
217 20261113T2312Z-ce818f-ornith-long-verify failed decode_tps=32.19
218 20261113T2330Z-ce818f-flash-32k-ab done decode_tps=75.49
219 20261113T2346Z-ce818f-flash-190k-goliath failed
220 20261113T2347Z-ce818f-flash-190k-goliath-v2 done decode_tps=71.63
221 20261113T2356Z-ce818f-flash-190k-spec3-omp done omp_decode_tps=43.6
222 20261114T0014Z-ce818f-flash-190k-split24-minp065 done omp_decode_tps=43.0
223 20261114T0017Z-ce818f-flash-190k-split22-astra-mtp done omp_decode_tps=40.0
224 20261114T0020Z-ce818f-flash-190k-dflash2 done omp_decode_tps=27.2
225 20261114T0023Z-ce818f-flash-190k-split24-astra-final done omp_decode_tps=46.5
226 20261114T2024Z-9de4c4-ornith-2card-4k done decode_tps=0.0
227 20261114T2027Z-9de4c4-ornith-2card-4k-r2 done
228 20261114T2028Z-9de4c4-ornith-iq-moe-ab failed
229 20261114T2029Z-9de4c4-ornith-mtp-iqv1 done
230 20261114T2037Z-9de4c4-ornith-build-sweep done
231 20261114T2043Z-9de4c4-ornith-d4-4k-best aborted
232 20261114T2044Z-9de4c4-ornith-fullctx done
233 20261114T2049Z-9de4c4-ornith-fullctx-kernel-ab done
234 20261114T2057Z-9de4c4-ornith-omp-turn done decode_tps=37.22
235 20261114T2111Z-9de4c4-q36-2card-validate failed
236 20261114T2114Z-9de4c4-q36-2card-validate2 done
237 20261114T2115Z-947360-flash262k-short-realuse done decode_tps=56.69
238 20261114T2120Z-9de4c4-q36-pipeline-ab done
239 20261114T2122Z-947360-flash262k-omp-realturn aborted
240 20261114T2125Z-947360-flash262k-deep-200k done prefill_tps=538.9
241 20261114T2127Z-9de4c4-q36-pipeline-check done
242 20261114T2133Z-9de4c4-q36-pipeline-real done
243 20261114T2146Z-9de4c4-castagna-ornith done
244 20261114T2147Z-9de4c4-castagna-ornith2 done
245 20261114T2151Z-9de4c4-q36-pipeline-fixed done
246 20261114T2155Z-9de4c4-q36-pipeline-fixed2 done
247 20261114T2159Z-9de4c4-q36-pipeline-fixed3 done
248 20261114T2204Z-9de4c4-q36-pipeline-fixed4 done
249 20261114T2208Z-9de4c4-q36-pipeline-fixed5 done
250 20261114T2210Z-947360-ab-castagna failed
251 20261114T2212Z-947360-ab-castagna2 failed
252 20261114T2212Z-9de4c4-q36-pipeline-samebuild done
253 20261114T2216Z-947360-ab-castagna3 failed
254 20261114T2216Z-9de4c4-q36-pipeline-samebuild done
255 20261114T2221Z-9de4c4-q36-pipeline-snapsplit done
256 20261114T2229Z-9de4c4-ornith-kv-ab done
257 20261114T2234Z-947360-flash262k-omp-realturn2 running
258 20261114T2235Z-59afbb-qwen27b-smoke failed
259 20261114T2242Z-947360-flash262k-omp-realturn3 aborted
260 20261114T2243Z-59afbb-qwen27b-ssd-smoke failed
261 20261114T2247Z-59afbb-qwen27b-coldgraph done
262 20261114T2248Z-9de4c4-ornith-spec-ab done
263 20261114T2252Z-947360-flash262k-omp-realturn4 done decode_tps=48.1
264 20261114T2254Z-9de4c4-ornith-kvf16 done
265 20261114T2258Z-9de4c4-ornith-real-turn-mtp done
266 20261114T2308Z-59afbb-qwen-tp-trace done
267 20261114T2308Z-9de4c4-ornith-mtp-root done
268 20261114T2312Z-947360-ab-stock failed
269 20261114T2314Z-947360-ab-stock2 failed
270 20261114T2316Z-9de4c4-ornith-mtp-overlap done
271 20261114T2322Z-9de4c4-router-switch done
272 20261114T2330Z-947360-ab-stock3 failed
273 20261114T2330Z-947360-f16ab-arm-a-int8 done decode_tps=48.97
274 20261114T2340Z-59afbb-qwen-real-omp failed
275 20261114T2345Z-947360-ab-stock4 done
276 20261114T2350Z-947360-ab-mxllama done
277 20261114T2354Z-1ba150-ornith-mtp-verdict done
278 20261114T2359Z-1ba150-ornith-mtp-regime aborted
279 20261115T0010Z-1ba150-ornith-mtp-realturn-pmin0 done
280 20261115T0015Z-947360-f16ab-arm-b-fp16 done decode_tps=69.45
281 20261115T0031Z-1ba150-ornith-mtp-depth done
282 20261115T0044Z-1ba150-ornith-powercap-ab done
283 20261115T0050Z-37e5de-qwen-native-omp failed
284 20261115T0110Z-37e5de-qwen-native-omp done decode_tps=5.7
285 20261115T0145Z-37e5de-qwen-split-ab failed
286 20261115T0200Z-37e5de-qwen-split-ab2 done
287 20261115T0215Z-37e5de-qwen-layer-mtp-closeout done
288 20261115T0300Z-37e5de-qwen-layer-accept failed
289 20261115T0305Z-37e5de-qwen-layer-accept done
290 20261115T0310Z-37e5de-flint-singlecard-ref done
291 20261115T1030Z-37e5de-flint-tp-native-qual done
292 20261115T1030Z-68222e-ornith-rocm10-build failed
293 20261115T1034Z-68222e-fixed-pipe-c1024 failed
294 20261115T1040Z-68222e-pipe-serialized-c1024 done prefill_tps=353.0
295 20261115T1043Z-68222e-event-fence-build done
296 20261115T1043Z-68222e-event-fence-c1024 failed prefill_tps=521.2
297 20261115T1044Z-68222e-pipe-no-sdma done prefill_tps=529.8
298 20261115T1045Z-68222e-fixed-pipe-bench done
299 20261115T1108Z-68222e-quiet-prefill done
300 20261115T1122Z-68222e-pipeline-matrix failed
301 20261115T1146Z-68222e-ornith-decode-ab aborted
302 20261115T1212Z-68222e-ornith-benchc2 done
303 20261115T1225Z-37e5de-flint-furnace-repack-ab done
304 20261115T1226Z-68222e-ornith-omp-fullctx failed
305 20261115T1226Z-68222e-ornith-omp-fullctx-r2 failed
306 20261115T1227Z-68222e-ornith-ctx-ladder aborted
307 20261115T1251Z-68222e-ornith-ctx-ladder-r2 done
308 20261115T1253Z-68222e-ornith-ctx-bisect done
309 20261115T1255Z-37e5de-flint-v2-repack-ab done
310 20261115T1257Z-68222e-ornith-ctx-bisect2 done
311 20261115T1300Z-68222e-ornith-split25-ctx done
312 20261115T1303Z-68222e-ornith-omp-fullctx-r3 failed
313 20261115T1304Z-68222e-ornith-omp-fullctx-r4 failed
314 20261115T1305Z-68222e-ornith-omp-fullctx-r5 aborted
315 20261115T1328Z-d40a54-ornith-depth-diag done
316 20261115T1328Z-d40a54-ornith-depth-diag2 done
317 20261115T1329Z-d40a54-ornith-profile-depth done decode_tps=24.7
318 20261115T1332Z-d40a54-ornith-gqa-ab done
319 20261115T1338Z-b66928-flint-v3-omp-check failed
320 20261115T1339Z-d40a54-ornith-rowmajor-ab aborted
321 20261115T1343Z-b66928-flint-v3-omp-check failed
322 20261115T1344Z-b66928-flint-v3-omp-check done
323 20261115T1348Z-b66928-flint-dflash-omp-check done
324 20261115T1352Z-d40a54-ornith-v2-parity aborted
325 20261115T1355Z-d40a54-ornith-v2-parity8k done
326 20261115T1359Z-d40a54-ornith-v2-serve-ab running
327 20261115T1401Z-d40a54-ornith-v2-omp running
328 20261115T1407Z-d40a54-ornith-v2-omp-baseline running
329 20261115T1409Z-d40a54-ornith-gqa24k running
330 20261115T1412Z-d40a54-ornith-tiled running
331 20261115T1414Z-d40a54-ornith-tiled2 running
332 20261115T1420Z-d40a54-ornith-tiled3 running
333 20261115T1423Z-d40a54-ornith-prof-g16 done decode_tps=32.9
334 20261115T1427Z-d40a54-ornith-buckets done
335 20261115T1436Z-d40a54-ornith-moe running
336 20261115T1457Z-854091-qwen-author-suite-s2 failed
337 20261115T1512Z-854091-qwen-author-suite-s2 failed
338 20261115T1514Z-854091-qwen-author-suite-s2 failed
339 20261115T1518Z-854091-qwen-patcher-build done
340 20261115T1623Z-854091-qwen-protocol-v3 failed
341 20261115T1625Z-854091-qwen-protocol-v3 failed
342 20261115T1655Z-d40a54-ornith-mtp-depth-sampled done decode_tps=36.1
343 20261115T1700Z-d40a54-ornith-base-arms done decode_tps=32.8
344 20261115T2040Z-d40a54-ornith-omp-mtp-qual failed decode_tps=30.26
```

</details>

<details>
<summary>ds41-iq1m · 966 card records, 178 decisions/notes</summary>

[ds41-iq1m/CARD-LOG.tsv](/srv/dev/projects/ds41-iq1m/CARD-LOG.tsv), grouped by day and lane. `line:run=rc` (return code or scheduler status). Column 8 points to the log. 934 regular local log paths confirmed; `*` = no regular in-scope file at that path. No inference that one row means one kernel, model load or successful benchmark. 569 rc=0, 290 rc=1, 31 rc=2, 21 rc=cancelled, 18 rc=queue, 14 rc=75, 7 rc=124, 4 rc=143, 4 rc=90, 3 rc=250, 3 rc=3, 1 rc=127, 1 rc=4.

```text
12-24 astra
10:probe65=1  12:probe65b=1  14:probe65c=1  16:probe65d=0  17:realflow65a=1
23:realflow65b=1  33:realflow65c=1  41:realflow65d=1  48:realflow65e=1  57:realflow65f=1
75:realflow65g=0  82:realflow65h=1  90:realflow65i=1  98:realflow65j=1  105:realflow65k=1
110:realflow65l=1  117:realflow65m=1  128:realflow65n=1  134:realflow65o=1  141:realflow65p=1
172:realflow66p1=0  188:avail66p=1  197:realflow66p2=1  211:realflow68p1=1  251:dbgflow68m6=1
256:realflow69p1=1  398:pre74all=1  415:pre74all2=1  432:pre75all=1  441:pre75all2=0
458:pre75ctl=1
12-24 attn
22:base_v6_r23=1  24:envtest1=0  25:envtest2=0  32:base_v6_r23b=1  37:r23_v4v5v6=0
47:r23_v7a_trial1=0  56:r23_v7a_only=0  61:r23_v4_only=1  108:r24_v8_trial1=0  149:r24_v9_trial1=1
151:r24_v9_trial2=1  155:r24_v9b_trial=1  161:r24_v9c_trial=1  177:r24_v9d_trial=1  182:r24_v9d_cmp=0
184:r24_v9t_trial=1  204:r25_v10ptr_ab=0  214:r25_v11_ab=0  298:r31_row1_v1=0  306:r31_row1_v2=0
312:r31_diag_v2=1  324:r31_diag_v2b=1  329:r31_row1_v3=0  338:r31_diag_v3=1  349:r31_row1_v4=0
360:r31_row1_v3s_cold=1  366:r31_row1_v3s_cold2=1  376:r31_row1_v3s_cold3=0  386:r31_m6_v11_abba=0  394:r31_m6_v11c_abba=0
417:r31_m6_v11d_abba=1  446:r31_m6_v11d2_abba=0  452:r31_m6_v11d3_abba=0  464:r31_m6_v12a_abba=0  474:r31_m6_v12a_abba2=0
481:r31_m6_v13c4_abba=0  499:w37-ours16-exact=0  506:w37-base1200=1  507:w37-ours1200=1  511:w37-ours16=1
515:w37-base16=1
12-24 cldraft
501:spec1=1  517:body1=143*  555:rep1=1*  556:draft1=2*  576:join1=1*
596:rep2=0
12-24 clkern
483:wide1=0  503:diag1=0  518:ab3-k2-p16=0  533:bal2=143  534:r4a=143
538:r4b=3  564:r4c=0
12-24 clload
566:load2=0  586:load5=1  589:hold1=1  592:hold2_1=143  599:hold3_1=1
600:norm1_32=1
12-24 clmega
523:mega1=1*  547:mega2-p16=1*  548:mega2-p1200=1*  569:mega3-p16=1  572:mega3-p1200=1
12-24 clmri
486:tr-a=0  553:real1=2  574:real2=1
12-24 clprefill
494:ops1=0  519:real1=1  520:tile1=1  521:ops2=0  542:probes3=2
562:probes4=0  563:real3=0  582:qualA=1  585:pack1=0  593:needleB=75
597:why1=1
12-24 clstate
522:stp1=1  544:stp2=2  546:s16=1*  561:stp3=1  587:stp4=0
12-24 clstep
488:tl_test1=1  492:tl16a=1  493:lb1=1  498:tl1200_cv0=0  508:op16_cv0=1
510:tl1200_cv1=1  513:op16_cv1=1  525:op16b=1*  526:op1200b=1*  536:lb2=0
571:lb3b=0
12-24 clunlock
485:lut-v1-st2=0  491:dense-v1=0  504:lut-v2-p12=0  531:lut-eng1=1  532:pl1-ab16=0
551:pl2-off16=2  552:pl2-on16=2  595:st16-off=0
12-24 csa
3:csa-base=1  5:envcheck=0  9:csa-base0=1  26:csa-contig1=0  35:csa-onlybase=0
44:csa-lean1=1  55:csa-lean2=0  68:csa-t3-vs-lean=1  70:csa-t3-vs-lean2=1  73:csa-t3-vs-lean3=1
78:csa-t3-vs-lean4=1  80:csa-t3-only=0  84:csa-t3-vs-t3nbw=0  89:csa-index-prefetch1=0  102:csa-rope-cache1=0
124:csa-t3g1=1  127:csa-t3g2=0  131:csa-t3g3-rev=0  152:csa-index-packedq1=0  156:csa-index-packedq2=1
160:csa-index-packedq3=0  179:csa-r3-a=0  181:csa-r3-lut-ab=0  192:csa-index-mx4g1b=0  213:csa-index-mx4s1=1
226:csa-index-mx4s2=0  233:csa-m1base=0  246:csa-m1-ded1=0  260:csa-m1-pair1=0  290:csa-m1-fast1=0
300:csa-m1-h2=0  309:csa-m1-h2v2=0  314:csa-m6-t3-fast=0  316:csa-m6-t3-fast2=0  327:csa-m6-t3-fast3=1
340:csa-m6-t3-fast4=1  344:csa-m6-t3-fast5=1  348:csa-m6-t3-fast6=0  362:csa-m1-h4=1  369:csa-m1-h4b=0
388:csa-r10g-check=0  389:csa-rawsel-1200=0  403:csa-rawsel-1200-b1=1  411:csa-rawsel-1200-b2=1  456:csa-chain-ab16=1
470:csa-chain-b16=0  477:csa-chain-b1200=0  528:csa-picks-probe=0  539:csa-q4-n10-v1=1  567:csa-win45-v1=1
580:csa-q4-n10-v2=1  584:csa-t3-diag-v1=0
12-24 dsdense
45:woa-lds-probe1=0  71:woa-lds-probe2=2  72:woa-lds-probe2b=2  77:woa-lds-probe2c=0  83:woa-lds-probe3=0
91:woa-lds-probe4=0  96:woa-stride-probe1=0  114:wqb-grid-probe1=0  119:wqb-nofence1=0  120:wqb-nofence2=0
136:wqb-pair1=0  139:wqb-tile512-1=0  143:tile-stride1=1  148:tile-stride2=0  157:tile-pad1=0
168:woa-pad1=0  195:wqb-fast1=0  201:wqb-s64-prod1=0  206:tile-wide1=0  212:prep-grid1=0
225:woa-q5-1=0  234:woa-512-1=0  239:woa-768-1=0  241:woa-v768-prod1=0  250:s64b512-1=0
255:s64b768-1=0  264:s64b512-prod1=0  357:s64-pad4-1=0  365:s64-pad3-1=0  390:qual6-1=75
397:qual6-2=0  442:r13-arms-m5=0  453:r15-wob-p64=0  549:wqb-s64s-1=1  581:wqb-s64-4a=1
588:q5waves-1=0  602:wqb-4a=0
12-24 dshead
4:dshead-head1=2  7:dshead-head2=250  11:dshead-head3=3  13:dshead-head4=0  18:dshead-head5=0
27:dshead-head6=0  31:dshead-head7=0  36:dshead-head8=0  46:dshead-head9=0  62:dshead-head10=1
66:dshead-head11=0  67:dshead-head12=0  69:dshead-head13=0  76:dshead-head14=0  101:dshead-head15=0
113:dshead-kfd1=2  123:dshead-kfd2=2  126:dshead-kfd3=2  129:dshead-kfd4=0  138:dshead-kfd5=0
145:dshead-kfd6=0  198:dshead-filter1=1  205:dshead-filter2=0  216:dshead-filter3=0  222:dshead-filter4=0
230:dshead-filter5=0  235:dshead-filter6=0  248:dshead-filter7=0  367:dshead-filter8=0  368:dshead-kfd7=2
383:dshead-kfd8=1  393:dshead-filter9=0  399:dshead-kfd9=1*  419:dshead-filter10=0  421:dshead-kfd10=1
424:dshead-filter12=0  427:dshead-filter13=0  435:dshead-kfd11=1  440:dshead-filter15=0  444:dshead-kfd13=1
454:dshead-kfd14=1  469:dshead-kfd16=0  480:dshead-filter16=0  529:dshead-headreal2=2  545:dshead-filter17=1
565:dshead-filter19=0  590:dshead-filter21=0
12-24 dsmoe
40:union-v1=0  51:union-v2=0  93:fast-v1=0  99:arms-v1=0  104:union-v3=0
107:arms-v2=0  116:arms-v3=0  121:arms-v4=0  133:router2-v1=1  135:router2-v2=0
142:arms-v5=0  150:arms-v6=0  153:arms-v7=0  164:arms-v8=0  167:arms-v9=0
178:arms-v10=0  189:arms-v11=0  210:split-v1=2  218:split-v2=2  220:split-v3=2
227:split-v4=2  258:split-v6=2  370:downred-v1b=0  373:rgemv-v1=1  377:rgemv-v1b=0
385:d_sdesc-v2=0  392:gu-sp-v1=0  400:wire-v1=1  410:wire-v2=1  423:wire-v4=0
426:dsw-v1=0  430:red2-v1=0  433:occ-v1=0  439:rw512-v3=0  445:rw512-v4=0
449:d512-v1=1  468:d512-v4=0  476:rfused-v1=0  479:rfused-v2=0  558:downpair1=1
568:downpair2=1  573:downpair3=1
12-24 dspark
2:attn-win-1=0  8:attn-win-2=0  15:attn-win-3=0  19:attn-win-4=0  29:attn-win-5=0
38:attn-win-6=0  53:gemv-1=0  63:gemv-2=1  65:gemv-3=0  74:gemv-4=0
79:gemv-5=0  85:gemv-6=250  87:gemv-7=0  88:gemv-8=0  92:gemv-9=0
95:gemv-10=0  106:attn-rp-1=0  122:hc-site-1=0  146:hc-wide-1=0  154:hc-fn-probe1=0
159:hc-fn-probe2=0  163:hc-pad-probe1=0  165:prof-hc-1=0  169:prof-more1=0  175:prof-opt1=0
180:prof-glue1=0  187:glue1=0  200:hc-fn-1=0  207:body-v2-1=0  215:gemv-pad-1=0
221:gemv-stride-1=0  237:diag-body-1=0  257:hits-body-1=0  372:tp3-split-1=1  382:tp3-split-2=1
391:tp3-split-3=1  404:tp3-split-4=1  436:tp3-split-5=1  443:tp3-split-6=0  450:tp3-split-7=0
460:tp3-diag-1=0  461:ring-probe-1=0  472:ring-probe-2=0  473:fp8-probe-1=1  530:j1-card-both1=1
583:j1-card-both5=1
12-24 experts
28:v6probe1=1  39:v6probe2=1  42:v6probe3=0  52:diag1=0  58:diag2=1
64:diag3=0  112:v7probe1=0  132:v7bprobe1=0  140:v7cprobe1=0  147:v7dprobe1=0
158:v7eprobe1=0  162:v7fprobe1=0  170:ab_v5_v7e=0  174:v7iprobe1=0  186:v7mprobe1=0
191:v7nprobe1=0  208:v7pprobe1=1  217:v7q5probe1=1  231:v8probe1=0  244:v8bprobe1=0
252:v8cprobe1=0  259:v8dprobe1=0  266:v8noact1=1  293:row1_v1=1  296:row1_v1b=1
303:row1_v2=0  305:row1_v3=0  317:tab81_v1=0  328:row1_v4=1  334:row1_v4b=1
336:row1_v4c=1  342:row1_v4d=1  354:row1_v5=0  358:q1_row1_v1=2  363:q1_row1_v1b=1
379:q1_row1_v2=1  387:q1_row1_v2b=1  402:q1_row1_v3=1  412:q1_row1_v3b=1  422:q1_row1_v3c=1
451:q1_dbg1=0  455:q1_dbg2=1  462:hybrid1=0  471:q1_dbg2b=0  482:q1_hybrid1=0
500:step34m1=1  514:q1_rowz1=2  541:q1_lut_eng1=2  557:q1_lut_v2=1  559:q1_lut_t1024=1
577:q1_lut_v4=0
12-24 flow
6:k4d_probe=0  20:ypair_probe=0  30:ypush_probe=0  34:ypush2_probe=0  43:peerpush_probe=0
49:chain_probe=0  60:peerprep_probe=1  81:peerprep_v7b=0  86:prep_ab_chain=0  97:chain_timing1=0
103:v7b_wincheck=0  111:coh_test0=0  118:chain_y_ab=0  125:chain_y_coh=0  130:chain_csa_ab=1
137:chain_csa_ab2=0  144:chain_y_split=0  166:v9_r4probe=0  173:chain_xstage=0  194:chain_flags=0
196:posthc_phases=1  199:posthc_phase1=0  224:sdma_test1=0  232:sdma_test2=0  238:peer_pull_test1=1
243:fuse_wait_ab=1  249:fuse_wait_ab2=0  253:fuse_wait_ab3=1  284:csam1_ab=0  292:chain_stamp1=1
297:chain_stamp2=0  301:posty_ab1=0  307:posty_parity1=0  313:ob_local_ab1=2  318:ob_local_ab2=0
322:rtr_fuse_ab1=1  331:shared_ov_chain1=0  333:whole_ov1=0  337:whole_ov_ab1=1  346:whole_ov_b1=0
355:all40_p16_ab=0  359:all40_p16_ab2=0  371:all40_p1200_ab=127  375:all40_p1200_ab2=2  381:all40_p1200_cand=0
401:aql_pipe_p16_ab=1  409:aql_pipe_p16_ab2=1  416:aql_pipe_p16_ab3=1  420:aql_pipe_p16_ab4=0  465:router_r1_probe1=1
484:router_r1_probe2=1  487:router_r1_ab_m1_p16=1  502:row1_gpu_probe1=1  512:router_r1_ab_m1_p16b=1  527:row1_gpu_probe2=1
543:k4pub_gpu_probe1=2  570:k4pub_gpu_probe2=0  578:idx_bf16_probe1=0
12-24 main
1:cardsh-test1=0  59:ops1=0  183:rf16-1=1  185:rf16-2=1  190:rfall-16=1
202:rfall-128=1  219:rfab-16=1  228:rfab-t3off=1  229:rfabl=1  240:rfm-pure_m6=1
242:rfm-mixed_s1=1  245:rffix=1  247:rfbest-16=1  254:rfwin=1  263:rfbest-16b=1
265:a1-t16=0  267:a1-p16=0  268:a1-p128=0  269:ab-a1-175100=0  270:ab-a2-175315=0
271:dense1-b1=0  272:ab-a3-175547=1  273:row1-v36-175902=0  274:ab-a1-175855=0  275:b1-on=0
276:row1-v48-180332=0  277:row1-v36-180335=0  278:b1-off=0  279:row1-v40-180457=0  280:row1-v36-180607=0
281:b1-dump=0  282:c1-t16=0  283:row1-v40-180819=0  285:c1-p16=0  286:c1-p128=0
287:d1-t16=0  288:row1-v48-181351=1  289:d1-p128=0  291:row1-v48-182147=0  295:e1-t16=0
299:e1-p16=0  302:e1-p2000=2  304:e1-p1200=0  310:f1-force3=0  311:f1-force6=0
315:g1-t16=0  319:g1-p16=0  320:h1-x16=0  321:h1-x128=0  323:h1-x1200=1
326:g1-t1200=0  332:i1-x16=0  335:k1-x16=0  339:j1-x1200=1  343:k1-x128=1
345:ab-i1-1=1  347:ab-k1-1=0  350:ab-i1-2=0  351:n1-x16=0  352:ab-k1-2=0
356:rv-attnout-1=0  364:q1-missing=1  374:abc-base-1=0  378:abc-exp-1=0  380:abc-attn-1=0
395:abc-base-2=1  405:abc-exp-2=1  406:abc-attn-2=1  407:q1-x16=1  408:q1-x1200=1
413:cap315-x1200=1  414:cap315-load=1  418:abc-base-2b=0  425:abc-exp-2b=0  428:abc-attn-2b=0
431:q1-x16b=0  434:q1-x1200b=0  437:cap315-x1200b=0  438:cap315-loadb=0  448:ov_26c75802-1200=0
457:ov_26c75802-ov_81e9bdae-1=0  467:ov_81e9bdae-ov_26c75802-1=0  490:cl_flow_16_1A=1  516:cl_flow_16_2B=0  524:cl_flow_16_3B=0
535:cl_flow_16_4A=0  537:cap315d240c=0  550:cl_flow_1200_1A=0  554:cl_csa_16_1A=2  575:cl_flow_1200_2B=0
591:any-test-1=0  594:cl_load_16_1A=0  598:cl_load_16_2B=0  601:cl_load_1200_1A=0
12-24 noram
505:q-ref1=1  509:g-1.220241=1  540:N1=2  560:N1=0  579:N2=0
603:N3=1*
12-24 xdown
21:down6-v1-probe=0  50:down6-v2-onecard-b=1  54:down6-v2-c=1  94:down6-v4-c=1  100:down6-v5-c=1
109:down6-v6-c=1  115:down6-v7-c=1  171:down6-v8-c=1  176:down6-v8-c2=0  193:iq1m-v7-c=0
203:iq2xs-v7-c=1  209:v9-c=0  223:iq2xs-v7-c2=0  236:noact-v9-c=1  261:v11-ab-c=0
262:diag-v9-c=0  294:v12-ab-c=0  308:v13-ab-c=0  325:row1-v1-ab=1  330:row1-all-ab1=1
341:row1-all-ab2=1  353:row1-v2-ab1=0  361:row1-v3-ab1=0  384:q8-dot4-v1-ab=1  396:q8-dot4-v1-ab2=0
429:q8-dot4-v2-ab=1  447:q8-dot4-v2-ab2=1  459:q8qual-off=1  463:cand-slc-1=1  466:cand-nosb-pb-noact=1
475:cand-gu88-1=0  478:q8qual-on2=0  489:q8qual-down=0  495:q8qual-gu88=1  496:q8qual-wired-down=1
497:q8qual-wired-on=1
12-25 accept
671:rr_fused1=1  683:rr_skip_mega6=1  688:rr_skip_mega6_v2=1  690:rr_skip_mega6_v3=75  722:spec_trace_m9_p12=queue
738:spec_trace_m9_p12b=0  750:c2_v3_engram_m12=0  753:c3_engram_p2c1_m12=0  757:c4_genplace_p2c1=0  762:c5_c6_c7_combined_cap33=75
766:margin_code1_cap33=0  776:c8_m25_ab_m14=75  797:held20_1=0  800:held20_2=0
12-25 clctx
811:far1=1  813:far3=124  815:far4=0  826:union1=1  833:split2-256k=0
836:split2-1m=1  845:long5a-256k=0  848:long6a-256k=0  867:rows1a=0  870:rows3a=1
12-25 cldense
774:r64-p1200=0  805:p8-ab=cancelled  807:p8-card1=1
12-25 cldraft
615:draft2=1  637:draft3=1
12-25 clint
617:parity81p16=0  619:cl_load_16_3B=cancelled  642:rewind1200=0
12-25 clkern
620:oa-waves1=cancelled  631:oa-waves2=cancelled  635:planes1=0
12-25 clload
626:hold4=0  638:norm3_19=1  645:norm4_21=0
12-25 clmega
618:mega4-p1200=1  625:mega4-p16=1  643:mega5-both=cancelled  650:mega5-p16=0  660:mega5-p1200=75
661:mega5-long-cool=cancelled  666:mega6-exact1200=0  678:mega6-exact16=0  679:mega7-residence=cancelled  682:mega6-trace=0
695:mega7-exact1200=0  696:mega7-exact16=0  698:mega7-trace-p1200=0  699:mega7-bits1200=0  701:mega7-single1200=0
702:mega7-single16=0  704:mega7-strict1200=0  705:mega7-strict16=0  706:mega8-exact1200=0  707:mega8-exact16=0
708:mega8-trace-p1200=0  713:mega9-exact1200=0  714:mega9-exact16=0  720:mega10-p1200=queue  721:mega10-p16=queue
727:mega11-p1200=0  732:mega12-p1200=0  733:mega12-p16=0  736:mega12-trace-p1200=0  737:mega12-trace-p16=0
740:coldsplit-p16=0  744:ovl1=1  755:mega13-p1200=90  756:down16-e16=0  763:mega14-p1200=0
764:mega14-e16=0  768:mega14r-p1200=0  769:mega14-trace-p1200=0  771:mega14-trace-p16=0  780:mega15-p1200=1
783:mega15c-p1200=1  787:mega15d-p1200=queue  788:mega15e-p1200=0  789:mega15e-e16=0  790:mega15e-trace=0
801:mega16-p1200=1
12-25 clmri
606:new-s315=2  609:new-s315all=1  640:cold-s315-g3=0
12-25 clpipe
792:side1=0  793:trace2=0
12-25 clprefill
639:why10=1  646:block4q1=0  653:width12=1  662:width14=0  667:tl15=0
681:owner16=0  697:gucold1=0  703:joint19=1  709:joint20=124  715:host21=0
719:jtrace22=queue  734:mtile24=0  735:jtrace23=0  741:mstep25=0  742:mtile25=0
748:last27=1  752:last28=124  761:last30=queue  773:last32=1  784:slide1=2
785:slide2=0  812:ced1=75  814:ced3a=2  816:ced4a=124  817:ced5b=0
820:dot1=0  828:dot2=0  830:qual1a=124  840:qual2=1  847:qual3=0
849:qual4=0  857:qual5a=0  859:qual5b=cancelled  862:qual5b=0  864:qual5c=0
865:own1=0  868:dqtoday1=0  869:dqlines1=0
12-25 clprose
765:text1=1  770:text2=0  777:survey1=0  782:survey4=0  786:survey5=0
791:survey6=0  795:trace1=0  796:early1=0
12-25 clrace3
794:v8ab1=0  798:exact9=0  803:v9held=cancelled  818:drafttrace1=0  831:long_m12k=1
838:long2_m12k=1  842:long3_m12k=75  844:prose_p12k=0  846:long4_m12k=0  851:routes_p12k=0
853:hunt1_m12k=0  856:hunt2_m12k=0  863:hunt3_m12k=0
12-25 clrace5
804:ends1-ex16=cancelled
12-25 clrule
778:ops4=250  781:ops4b=0  799:ops5=0  802:ops6=0
12-25 clstate
608:pm1=1  616:s16_1200b=cancelled  623:px1=cancelled  628:s16_1200c=cancelled
12-25 clunlock
610:st16-on=0  621:row1tiles=cancelled  655:fold1=0  668:offsets1=queue  673:offsets2=queue
674:offsets3=0  700:flat1=0  747:rows1=0
12-25 csa
605:csa-t6-v1=1  607:csa-mega-probe-v1=1  633:csa-real-verify-v2=1  634:csa-overlap-v1=0
12-25 dsdense
636:bfp24-1=0  641:bfp24-v2=cancelled  644:mixpair1=0  672:spec6-1=0  692:mixm6-1=0
693:mixm6-2=0  767:lane-m6-1=0
12-25 dshead
604:dshead-filter22=0
12-25 dsmoe
630:chat_capA=cancelled  649:pairs1=cancelled  651:pairs2=1  656:q8p1=3  657:q8p2=4
676:pipe2=1  685:pipe2d=1  687:pipe2b=0  723:pairs2b=queue  725:pairs2c=queue
726:pairs2d=queue  728:pairs2e=1  729:q8pqb1=1  731:q8pqb3=0  754:waves1=1
12-25 dspark
611:j1-dbg1=0  624:j1-dbg3=cancelled  648:rep-prose1=1  652:rep-prose2=0  654:draft-order1-a=1
686:bundle_mega6_1=1  691:bundle_mega6_3=75  694:bundle_mp_1=1  739:trace-commit1=1  743:commit-new1=0
749:commit-new2=0  758:bundle-abc1=0  760:body-v8-ab1=queue
12-25 experts
612:q1_lut_l2=0
12-25 flow
613:r0y_gpu_probe1=0  614:kavram_ab_p16=0  629:flow_v5_gpu_probe2=cancelled  647:flow_stack_ab_p16b=1  658:flow_aux_csa_p1200=1
664:flow_aux_p16=0  675:flow_aux_tp3_p1200=0  689:flow_aux_tp3_p1200b=0  712:flow_hostfast_p1200=1  718:flow_hostfast_p1200b=0
730:flow_csag2_probe1=1
12-25 main
622:cl_load_1200_2B=cancelled*  806:start10a=0  808:adapt1_1=1  809:adapt2_1=0  810:adapt2_2=0
819:long12a=75  821:long12b=75  822:long12c=0  823:long12d=0  824:long12e=1
825:long12f=0  827:long20a=0  829:long20b=0  832:long20c=124  834:long20d=0
835:prose12b=0  837:long20e=0  839:prose12c=queue  841:prose12d=0  843:prose12e=0
850:comb1=1  852:comb2=1  854:tile20a=0  855:tile20b=1  858:floor_a=124
860:floor_b=0  861:floor_c=0  866:judge20a=0
12-25 noram
627:N4=1*  632:X1=0
12-25 onelayer
659:oneattn_p1=1  663:oneattn_ab16=0  669:one2q_ab16=queue  684:one2q_mega6_p16=1  711:gpuroute_mega6_p16=1
716:gpuroute_mega6_p16b=0  745:onelayer_ab_p1200=1  746:onelayer_ab_p1200b=0  751:wbhead_mega12_p1200=0  759:intertok_both1=queue
772:copycut_m1_both1=1  775:copycut_m1_both2=1  779:intertok_both2=1
12-25 prefill2
665:tilepipe1=0  670:sl1d_probe1=queue  677:sl1d_probe2=0  680:sl1d_db1=1  710:q8_owner1=0
717:k32_probe1=0  724:gpuroute1=queue
12-26 astra1
888:front-exact-r8=0*  891:attn-exact-r9=0*  895:shared-exact-r10=75*  904:down-router-shared-exact-r12=0*
12-26 astra2
875:targetrows1=1*  877:targetrows2=0*  881:hill1=1*  887:hill2=0*  890:control1=0*
898:hill3=0*  903:down-exact-r6=0*
12-26 astra3
876:order1=1*  879:selectearly-exact1=0*  882:selectcombined-exact1=0*  889:realbounds12k=cancelled*  892:realbounds12k-full=0*
896:realselect-r7=0*  899:radixwidth-r8=0*
12-26 clctx
872:rows1b=0  873:rows3b=0  878:rows3c=0  884:idx1a=1  893:idx1c=queue
894:idx1e=75  897:idx1d=0  900:idx1b=0  907:all1=1  908:all1b=90
932:kern1m_a=0  952:cs1_s36=90  953:cs2_auto=0  954:cs3_auto=0  957:cs4_s36=0
12-26 clprefill
871:dqwhole1=0  874:dmodel1=1  880:dmodel2=90  883:stage1=75  885:stage1b=0
886:dmodel256=0  901:prose1=1  906:prose2=1  909:why2=0  910:draft256=1
914:draft256b=0  916:draft1m=0  920:comb1m_a=0  921:comb1m_b=0  923:comb256_a=0
925:comb256_b=0  926:comb12_a=0  927:comb12_b=0  933:score1m_on=0  934:score1m_stack=0
935:scoresh_stack=0  936:scoresh_on=0  937:scoresh_on_r=0  938:scoresh_stack_r=0  939:novel_read1=0
940:score1n_stack=0  941:score1n_on=0  951:steptrace1=0  955:look1m=0  956:short_mri1=0
958:look1h=0  959:draftrec1=1  963:draftrec2=0  964:draftrec3=1  965:draftrec4=0
966:draftrec5=0
12-26 clrace3
902:gudeal2=0  905:whole1=0  911:slots1m=0  912:slots1mb=0  913:slotsauto1=1
917:slotstwo1=0  918:slotstwo1m=0  960:words1m=0  961:wordsshort=0  962:words1mq=0
12-26 main
915:chat1=1  919:chat2=1  922:chat3=0  924:chat4win=0  928:chatlong=0
929:bundleq1=0  930:bundleq2=0  931:bundleq3=0  942:ms1_r2=0  943:ms1_r1=0
944:ms1_r1b=0  945:chatsave_one=0  946:chatsave_two=0  947:ms1_r1c=0  948:far1m_one=0
949:far1m_two=0  950:far1m_three=0
```

[ds41-iq1m/LEARNED.tsv](/srv/dev/projects/ds41-iq1m/LEARNED.tsv): decisions by source line, including offline rejections. Column order differs between engines; D = DROP, L = LEARN, R = RESULT. No claim that RESULT means accepted.

```text
12-25 accept
59L:prose_with_draft  70D:prose_with_draft  86L:prose_with_draft  90L:spec_engram_disk_wait
97L:placement_cold_misses  104R:engram_l1_scale_io  105L:engram_l1_scale_io  107R:
110L:m25_routed_dispatch  120L:m25_routed_dispatch_held20  125L:m25_routed_dispatch_held20_p2
12-25 clctx
130L:wave_score  133L:wave_score  134L:host_wait  135R:
139R:attention_core
12-25 cldense
117L:dense_q5k_row1
12-25 clmega
25L:code-residence  39L:combined-init-router-dense  48L:combined-short  49D:combined-residence
51D:combined-trace  62D:routed_M6  63L:dense_and_routed_M6  64R:
65R:  67L:routed_M6  74L:routed_M6  79D:csa_m1
82L:csa_m1  95L:routed_experts_one_row  108L:routed_experts_one_row  111L:dense_q5k_row1
112R:  113R:
12-25 clpipe
114L:exchange between the cards (copy, reduce_dir)  124D:card 1 waits in attention: rows of the output product of strip 0 
12-25 clprefill
1D:prefill_gu  5D:prefill_gu  7L:prefill_gu  8D:prefill_gu
9D:prefill_gu  28L:prefill_tiles  40D:prefill_experts  41D:prefill_gu
42D:prefill_gu  43D:prefill_attention  61L:prefill_attention  68L:gate_up_cold_inputs
76L:prefill_router_host  89L:prefill_start_and_last_layer  115R:  116R:
129D:prefill_tile_waits  131L:prefill_layers_20_39  132R:prefill_q5k_products  136D:prefill_q5k_products
137L:prompt:engram_layers_1_14  138L:dense_q5k_m6
12-25 clprose
122D:ram_experts_in_draft_run
12-25 clrace3
119L:draft_and_commit  128D:draft_and_commit
12-25 clrace7
127D:down_six_rows
12-25 clrace8
126D:routed_experts_prompt_iq1s
12-25 clunlock
2L:routed_M6  3D:gate_up  11D:gate_up  12D:routed_M6
16L:routed_M6  17D:gate_up  18D:routed_M1  19D:gate_up
21D:routed_M6  22D:down  23D:gate_up  24D:gate_up
26D:down  27D:down  29D:down  30D:down
32D:routed_M6  33D:gate_up  35D:routed_M1  44L:down
46D:gate_up  52D:gate_up  66L:gate_up  85L:down_m6_iq1s
118D:gu_m6_iq1s  123D:gu_m6_iq1s
12-25 dsdense
4D:dense_projections_6  6L:dense_m1_launch  45L:dense_one_row  60L:dense_m6
103D:dense_q5k_m6  106L:dense_q5k_m6
12-25 dsmoe
13L:dense_one_row  55L:dense_one_row  56L:dense_one_row  73D:dense_one_row
80L:dense_one_row  81L:dense_one_row  91L:dense_one_row  92D:dense_one_row
93D:dense_one_row  94D:dense_one_row  96D:dense_one_row  98D:dense_one_row
100D:dense_one_row  101D:dense_one_row  102D:dense_one_row
12-25 dspark
78L:commit  87L:draft_body_glue  99D:draft_body_attn_dense
12-25 flow
10L:flow_stack_host_copy_router  20L:overlap_and_csa_p1200  34L:aux_queue_and_stack_p16  47L:flow-aux-queue-tp3
57L:flow-aux-queue-tp3  77L:flow-host-fast-wb
12-25 onelayer
31L:one_row_attn_entry  58L:one_row_all3_ffn_2q  75L:one_row_gpu_route_m1  83L:r0_and_routed_copy_pub
84R:  88L:host_end_of_step_logit_copy  109L:copies_small_launches  121L:intertok_pause
12-25 prefill2
14D:prefill_asymmetric_r1  15D:prefill_monolithic_1024  36L:prefill_tilepipe  37D:gemm_lds_stage
38D:gemm_k32_wide  50L:prefill_gemm_sl1d_db  53D:prefill_k16_to_2k8  54D:prefill_card1_row_rebalance
69L:prefill_q8_owner_bundle  71D:prefill_score_2tok  72D:prefill_attn_r1_rebalance
12-26 astra1
142D:expert_shared_products  143D:expert_direct_codes  144D:dense_direct_codes  145D:dense_compact_stream
146D:expert_radix81  147D:expert_native_trits  150D:expert_native_schedule  151D:expert_compact_lut
152D:dense_p8_one_row_lifetime  153D:dense_p8_cooperative
12-26 astra2
149D:attention-in-p8  155L:attention-in-p8  157L:attention-in-p8  163D:down-toks-structure
12-26 astra3
158D:index_pipeline  162D:index_pipeline
12-26 clctx
148L:attention_core  156L:index_scan  159L:index_scan  167L:index_scan
176L:decode_kernels_default  178L:chat_ram_expert_waits_at_1M
12-26 clprefill
141L:dense_q5k_m6  154L:dense_q5k_m6  160L:dense_q5k_m6  166L:dense_q5k_m6
171L:dense_q5k_m6  172L:dense_q5k_m6  175L:dense_q5k_m6  177D:dense_q5k_m6
12-26 clrace3
140L:early_expert_fetch  161D:routed_experts_gate_up  164L:routed_experts_2_to_6_rows  165L:routed_experts_2_to_6_rows
168L:ram_expert_waits_at_1M  169D:ram_expert_waits_at_1M  170D:ram_expert_waits_at_1M  173L:ram_expert_waits_at_1M
174D:routed_experts_2_to_6_rows
```

</details>

<details>
<summary>hy41-flash · 404 card records, 267 decisions/notes</summary>

[hy41-flash/CARD-LOG.tsv](/srv/dev/projects/hy41-flash/CARD-LOG.tsv), grouped by day and lane. `line:run=rc` (return code or scheduler status). Column 8 points to the log. 404 regular local log paths confirmed; `*` = no regular in-scope file at that path. No inference that one row means one kernel, model load or successful benchmark. 246 rc=0, 94 rc=1, 31 rc=6, 16 rc=75, 7 rc=5, 4 rc=3, 2 rc=4, 1 rc=2, 1 rc=9, 1 rc=76, 1 rc=97.

```text
12-24 attn
5:win1=0  6:idx1=1  7:st1=1  11:sw1=0  14:w3=1
27:n2=1
12-24 draft
4:mm1=0  10:mm2-ops1=0  18:mm3-attn1=0
12-24 dsexp
13:bench_r1_arms2=2  20:bench_r1_v5=0  26:bench_r2_v6=0  29:bench_ro1=0
12-24 ffn
23:ffn1=1  28:ffn2=0
12-24 flow
22:flow1=1  30:pair1=0  31:bridge1=0
12-24 kexp
3:q8_2=1  9:pack_2=1  17:pack_3=1  24:pack_4=1  32:pack_5=0
12-24 prefill
1:gemm-1=0  2:micro-2=1  8:micro32-c0=0  12:micro32-c2b=0
12-24 q8
15:r1=0  19:r2=1  21:r3=1
12-24 synth
16:step1=1  25:step2=0
12-25 attn
37:n3=0  53:slice1=0  62:ordered1=1  97:beside1=1  99:beside2=1
102:beside3=1  105:beside4=0  109:joined1=0  187:bundle1=0  218:s2first=1
12-25 balance
46:gather1=0  51:push2=0  63:combo1=0  74:combo2=0  80:stripe_smoke1=0
83:stripe1=0  88:bundle2_smoke1=1  115:exp_fused1=1  185:gu_s64_v4b=0
12-25 core
34:first1=1  45:first3=0  50:first4=0  58:first5=0  59:first6=0
68:first7=75  71:first8=0  81:first10=0  85:first11=0  91:stripe1m=0
92:stripe1m_end=0  93:trace1=0  94:first12=0  122:stripe1m_q8s=0  130:seed0=0
136:seed1200=1  140:seed1200b=0  142:longtest1=0  146:longtrace1=0  150:stripedfast0=1
152:stripedfast1=1  156:stripedfast2=1  163:stripedfast4=0  164:longfast1=0  165:longfasttrace1=0
172:longfastscan1=1  174:longfastscan2=0  183:acc1=1  192:acc2_plain=1  196:acc3_plain=1
197:acc4_plain=0  198:acc4_multi=1  203:acc5_multi=1  207:acc6_multi=0  219:judge1_plain=1
12-25 decode3
211:en2a=75  216:en2b=75
12-25 draft
38:mm4-attn2=0  64:whole1=1  84:whole2=0  86:whole3=1  90:whole4=0
114:whole5=1  119:whole6=0  125:whole7=1  128:whole8=0  134:whole9=0
155:whole10=0  161:whole11=0  170:whole12=1  173:whole13=1  176:whole14=1
177:whole15=1  178:whole16=1  179:whole17=1  180:whole18=1  181:whole19=1
182:whole20=1  195:whole21=0  204:loop1=1  205:loop2=75  212:loop3=0
12-25 draft2
202:rows1=1  206:rows2=1  209:rows3=1  221:rows4=75  223:rows5=0
224:spec1h=0  225:full1=0  227:copy1=75  228:few1=1  229:few2=0
230:trace3=0  231:relay2=1  232:relay3=0  233:rmc1=0  234:rmc2=1
235:pair1=0  236:trace4=0  237:walk1=0  238:ram1=1  239:raw1=1
240:raw1b=0  241:ram1b=0  242:raw2=0  243:raw3=0  244:raw4=1
245:raw5=0  246:raw6=0  247:raw7=0  248:long1=0  249:trace5=0
250:raw8=1  251:trace6=0  252:trace7=0  254:one1=0
12-25 dsexp
35:bench_r2_v7=1  57:pack1=1  61:pack2=0  65:pack3=0  72:tabg=0
87:lowreg=0
12-25 ffn
41:ffn3=1  49:ffn4=1  55:tp8=0  98:pack_smoke1=0  100:pack_ab1=0
103:pack_ab2=75  108:join_one=0  118:next_one=0  129:next_two=0  135:ahead_two=0
139:ahead_speed=0  167:rows1=0  189:rows2=0  194:rows3=0
12-25 flow
42:pair2=0  43:layer1=0  75:roles1=1  77:roles2=1
12-25 kexp
36:pack_6=1  48:pair8=0
12-25 math
40:head1=0
12-25 plain2
215:l2_first=0  217:l2_trace=1
12-25 pq2
201:ov1=0  213:rows2=0
12-25 prefill
95:v5-64-c0=0  96:v5-64-c2=0  116:v6-64-c0=0  133:v6-64-c2b=0  151:v7-64-c0=0
158:v7-128-c0=0  160:v7-128-c2=0  210:eng3-b32=1
12-25 q8
39:round_a=1  47:round_b=1  70:attn_stream1=0  82:attn_c2_c3=0  89:fuse_norm1=1
149:substage1=0  175:merge1=0
12-25 split
112:splitq_one=0  120:splitq_bits=9  123:splitq_bits2=1  126:splitq_bits3=0  131:splitq_trace1=0
138:splitr_one=0  143:splitr_trace1=0  154:splitr2_one=0  157:splitr2_trace1=0  166:splitr3_trace3=0
169:split_self1=0  193:splitq2_b=0  253:krow1=1
12-25 synth
33:step3=0  44:step4=0  52:step5=0  54:step6=3  56:step7=3
60:step8=3  66:guard9=0  67:step9=0  69:guard10=0  73:step10=0
76:guard11=0  78:step11=1  79:step11b=3  101:real13guard=0  104:real13speed=0
106:real14trace=0  107:real15best=75  110:real16guard=0  111:real16speed=0  113:real16trace=1
117:real16trace2=0  121:real17guard=0  124:real17speed=1  127:real17speed2=75  132:real18guard=0
137:real18speed=1  141:real19trace=0  144:real19trace2=0  145:real20guard=1  147:real20guard2=0
148:real20sites=0  153:real21clocks=0  159:real22speed=1  162:real22guard=0  168:real23guard=0
171:real23speed=0  184:real24first=1  186:real24b=75  188:real24trace=0  190:real26a=0
191:real26b=0  199:real26c=0  200:real26d=0  208:real27slide=0  214:real29nudge=75
220:real29own=1  222:real29own2=0  226:copyref=0
12-26 decode3
333:relay64a=0  339:wide64a=0  340:wen1920a=6  341:wen1920b=0  342:trace64a=0
352:one64a=0  376:cut2=1  377:cut3=1  378:w4ref1=0  379:w4kl-trunk=0
381:w4ref2=0  382:w4kl-out=0  384:cut4=75  385:cut5=0
12-26 draft2
255:two1=0  256:acc9=0  257:far1=0  259:tail1=1  260:tail2=0
261:trace8=0  262:next1=0  263:far2=0  265:en31=0  267:climb11=1
268:climb21=1  269:climb22=0  270:climb31=0  271:far3=0  272:texts1=0
275:climb41=0  278:climb51=0  281:trace9=0  282:climb61=0  283:trace10=0
284:climb71=0  285:texts2=0  291:climb81=0  364:climb91=0  366:base12a=0
367:cut1=0  372:w4q1=0  383:rows81=0
12-26 ffn
343:small64a=0  353:small1920a=0  358:trace64b=0  360:trace128a=0
12-26 plain
344:sites1920a=0  345:same1920a=0  349:sums64a=0  356:rows1920a=0  359:rows128all1920a=0
361:rows-ends31a=0  365:rows-short31a=0  387:p0a=76
12-26 prefill
273:eng8-b32=0  274:eng8-b64=5  276:why-b64=5  277:v9-b64-code=0  279:v9-b64-de=5
280:v8-b32-speed=0  286:v10-b64-de=0  287:v10-b64-codetool=1  288:v10-b64-codetool=75  289:v10-b64-tool-a=6
290:v10-b64-tool-b=6  292:v10-b64-tool-c=6  293:v10-b64-tool-d=6  295:v13-b64-tool-a=6  296:v13-b64-tool-b=6
297:v13-b64-tool-c=6  298:v13-b64-tool-d=6  299:v13-b64-tool-e=6  300:v13-b64-tool-f=6  301:v13-b64-tool-g=6
302:v13-b64-tool-h=6  303:v13-b64-tool-i=6  304:v13-b64-tool-j=6  305:v13-b64-tool-k=6  306:v13-b64-tool-l=6
307:v13-b64-tool-n=0  308:v13-b64-de-a=0  309:v13-b64-code-a=0  310:v13-b128-de-a=0  311:v13-b128-tool-a=5
312:v13-b128-code-a=0  313:v13-b128-tool-b=5  314:v13-b128-tool-c=5  315:v13-b128-tool-e=5  316:v14-b128-tool-a=6
317:v14-b128-tool-b=6  318:v14-b128-tool-c=6  319:v14-b128-tool-d=6  320:v14-b128-tool-e=6  321:v14-b128-tool-f=6
322:v14-b128-tool-g=6  323:v14-b128-tool-h=6  324:v14-b128-tool-i=6  325:v14-b128-tool-j=6  326:v14-b128-tool-k=6
327:v14-b128-tool-l=6  328:v14-b128-tool-m=6  329:v14-b128-tool-n=6  330:v15-b64-arms=0  332:v15-b64-arms2=0
335:v16-b64-arms1920=0  336:v17-b64-arms1920=75  337:v17-b64-full1920=0  338:v17-b64-prod384=0  347:v20-ends-a=0
354:repack-a=0  362:merged-ref-a=0  363:merged-long-a=1  386:merged-long-b=0
12-26 split
258:krow1b=1  264:krow4=1  266:krow4b=0  294:diag1=0  331:rows64a=0
334:heads64a=0  346:attend64a=0  348:attend64b=0  350:attend1920a=0  351:latents64a=0
355:bundle1920a=0  357:ends26a=0  368:tail_first1=1  369:tail_first2=1  370:tail_ref1=1
371:tail_ctl1=4  373:tail_ctl2=4  374:tail_ctl3=0  375:tail_ref1920=0  380:long_full2=75
12-27 plain
388:p0b=1  389:p0c=1  390:p0d=0
12-27 unbound
391:u1chat=0  392:u2kl=0  393:b-80=0  394:b-70=0  395:b-60=0
396:b-50=0  397:b-40=0  398:u-needle=75  399:i8a=0  400:i8ref=0
401:plain1=0  402:m1=0  403:needle2=1  404:needle3=97
```

[hy41-flash/LEARNED.tsv](/srv/dev/projects/hy41-flash/LEARNED.tsv): decisions by source line, including offline rejections. Column order differs between engines; D = DROP, L = LEARN, R = RESULT. No claim that RESULT means accepted.

```text
12-25 core
3R:acc4_plain  10R:acc5_multi  13R:acc6_multi
12-25 decode3
11D:engram-layers  18R:en2a  24R:en2b  27D:engram-beside
12-25 draft
6R:loop1  8R:loop2  20R:loop3
12-25 draft2
7R:rows1  9R:rows2  15R:rows3  29R:rows4
30R:rows5  31R:spec1h  32L:experts gate/up and down for several positions  34L:experts+router+choice
35D:expert_list  36R:few1  37L:Engram+head+layer0  38R:trace3
39L:sites+expert_list  40L:attention_core  41R:rmc2  42D:attention_core_k4_only
43L:attention_core_and_expert_down  44R:trace4  46L:ffn_first  49L:host_and_wait
51L:sites  53D:gate_up  54R:raw3  55R:raw3
56D:experts  57L:attend_gate  58L:experts  61D:sites
62L:sites  64R:long1  70R:trace5  71D:ffn_first+core+down
73L:ffn_first+core+down+engram  74R:trace7  76L:whole plain step, choice of changes
12-25 ffn
4D:ffn_out  17D:site+next_launch  52D:ffn_out  59D:site+next_launch
60D:sites, serial trips  63D:sites, polls  72D:split_last
12-25 plain
1D:site_ffn+ffn_first+ffn_in  26D:site_ffn+site_attn  45D:k-row mixing sites k=4  47D:ffn_first k=4
50D:ffn_first one row  65D:head, argmax, site_head, dense layer 0  66D:sites, exchange  68D:experts
69D:expert gate/up IQ4_XS  75D:code cache, tails
12-25 plain2
2D:site  12D:ffn_out  19D:launch gap  22R:l2_first
12-25 pq
16D:prefill products
12-25 pq2
5L:exchange  21L:dense_Q8  25D:rest
12-25 split
48D:expert_down  67D:expert_gu_down
12-25 synth
14R:real27slide  23R:real29nudge  28R:real29own  33R:real29own2
12-26 coordinator
246D:W4 dense trunk
12-26 decode3
95D:sites, waits on the x8 link of card 1  96D:sites of 2 to 4 rows, waits on the x8 link  97D:router pick of 2 to 4 rows, x8 link  98D:Engram partials early in vj_hy41_site_en_kv, one row
99D:Engram product of 2 to 4 rows, card 1 with units of its own  100L:last site of 2 to 4 rows (rk_hc_site)  105D:draft head screen at 6 bits  106D:draft head screen at 5 or 4 bits
107D:draft head: correction c only bounded, not computed  119D:attend+gate  126D:ffn_out of 2 to 4 rows, new kernel  134L:prefill relay exchange
177R:prefill relay exchange  180R:relay64a  182L:expert products at 64 rows  187L:prefill experts, wide reads of x
188R:wide64a  189L:prefill experts, reads of x, 64 rows  190L:prefill experts model against wide64a  191R:wen1920a
192R:wen1920b  193L:prefill experts with wide reads in the whole engine  204R:trace64a  205L:prefill experts, all four tile classes of a direction in one laun
216D:prefill experts, one launch, every block of weights read once  217D:prefill expert tiles of 16 at 128 and 256 rows  222D:issue losses of the expert tiles of 8, 128 rows  223D:experts-group-count
234R:cut2  235R:cut3  236R:w4ref1  238R:w4kl-trunk
240R:w4ref2  241R:w4kl-out  247R:cut4  248R:cut5
249D:confidence-gated top-k experts
12-26 draft2
77L:whole plain step, best choice  78R:acc9  79L:whole plain step, best choice  80L:tails: code of the next kernel
81R:trace8  84L:cold code of attention and expert launches  88R:far2  89L:Engram block: product computed three times, three launches
91D:q_b+k_b+norm order of groups down of several rows shared out even  92D:q_b+k_b+norm order, gate/up table beside the first reads, 32 gate  93L:q_b+k_b+norm order, gate/up table beside the first reads, 32 gate  94L:six kernel forms for passes over several rows and the draft step 
102R:far3  103R:texts1  108L:draft step: ten large sums with their norms in one launch verify   112L:draft step: first doorbell, sums with norms, joined small launche
115R:trace9  116L:host: launch lists of the next pass kept and patched first doorbe  117R:climb61  118R:trace10
120L:expert down of 2 to 4 rows in tiles, each weight decoded once  123R:climb71  124R:texts2  129L:code of the next kernel, cells on the link at the end of a launch
130R:climb81  224R:climb91  226R:base12a  227R:cut1
242R:w4q1  243L:ffn_first of 2 to 4 rows, cells over the link (@walk8)  244R:rows81
12-26 ffn
82D:cold code q_b+k_b+norm  194L:prefill: index store, plan, query norm, top 16  206L:prefill: small launches in the whole engine  213R:trace64b
214D:prefill: eight matrix products  215R:trace128a  245D:prefill int8 v_dot4 diag
12-26 plain
83D:card-memory rate  85D:fixed cost per launch  101D:loading the weights  195L:prefill sites, 64 rows
196L:dense products, exact way, 64 rows  200L:adding up the pieces of the matrix products  201D:volume of the partial sums  209L:128 rows with the sums of 64 rows
212R:rows128all1920a  218L:128 rows with the kernels of ways 30 and 26  221R:rows-ends31a  225R:rows-short31a
12-26 prefill
104R:eng8-b32  109R:eng8-b64  110R:why-b64  111R:v9-b64-code
113R:v9-b64-de  114R:v8-b32-speed  121D:--even  125R:v10-b64-de
127R:v10-b64-tool-a  128R:v10-b64-tool-b  131R:v10-b64-tool-c  132R:v10-b64-tool-d
133R:v10-b64-tool-d  137R:v13-b64-tool-a  138R:v13-b64-tool-b  139R:v13-b64-tool-c
140R:v13-b64-tool-d  141R:v13-b64-tool-e  142R:v13-b64-tool-f  144R:v13-b64-tool-g
145R:v13-b64-tool-h  146R:v13-b64-tool-i  147R:v13-b64-tool-j  148R:v13-b64-tool-k
150R:v13-b64-tool-l  151R:v13-b64-tool-n  152R:v13-b64-de-a  153R:v13-b64-code-a
154R:v13-b128-de-a  155R:v13-b128-tool-a  156R:v13-b128-code-a  157R:v13-b128-tool-b
158R:v13-b128-tool-c  159R:v13-b128-tool-e  160R:v14-b128-tool-a  161R:v14-b128-tool-b
162R:v14-b128-tool-c  163R:v14-b128-tool-d  164R:v14-b128-tool-e  165R:v14-b128-tool-f
166R:v14-b128-tool-g  167R:v14-b128-tool-h  168R:v14-b128-tool-i  169R:v14-b128-tool-j
170R:v14-b128-tool-k  171R:v14-b128-tool-l  172R:v14-b128-tool-m  173R:v14-b128-tool-n
174R:v14-b128-tool-n  175R:v15-b64-arms  179R:v15-b64-arms2  183R:v16-b64-arms1920
184R:v17-b64-full1920  186R:v17-b64-prod384  198R:v20-ends-a  207L:q8_dense
219R:merged-ref-a  220R:merged-long-a  250L:prompt_reading_in_the_decode_engine
12-26 split
86R:krow1b  87D:krow_pass  90L:host time before the first launch and code tails of a round  122D:expert gate/up of 2 to 4 rows
135D:dense products  136R:diag1  143L:dense products  149R:diag1
176R:rows64a  178L:weighted latents and 64-row pieces  181R:heads64a  185L:q_b k_b v_b routed_up 64 rows
197L:attend  199L:attend  202L:attend  203L:latents
208L:latents, passengers, small launches  210R:ends26a  211D:prefill exchange beside calculation  228R:tail_first1
229R:tail_first2  230R:tail_ref1  231R:tail_ctl1  232R:tail_ctl2
233R:tail_ctl3  237R:tail_ref1920  239R:long_full2
12-27 plain
251L:expert_up
12-27 unbound
252R:u1chat  253R:u2kl  254R:b-80  255R:b-70
256R:b-60  257R:b-50  258R:b-40  259R:u-needle
260R:i8a  261R:i8ref  262R:plain1  263R:m1
264R:needle2  265R:needle3  266D:INT8 reading (way 32)  267D:T4 INT8 sums over cards
```

</details>

<details>
<summary>Qwen4 swarm · 125 log files</summary>

[TRIALS.md](/srv/dev/projects/qwen4-race/swarm/TRIALS.md) and [log directory](/srv/dev/projects/qwen4-race/swarm/log). Stems below; append `.log`. Includes gate and infrastructure logs.

```text
ablit1  ablit_live  all1  arp1  attn1  au  audit-stopped  audit
cap  capstep  cert1  cert2  chat0  chat1  chat2  clk
clk2  clk3  clockstep  clockstep2  copy1  cut1  cut2  cut3
defer  draft1  dump  even  full1  fx_full  fx_split  gate_cut1
gate_drafts1  gate_exchange  gate_half1  gate_mean1  gate_meancap  gate_pick1  gate_plain  gate_sens1
gate_sens2  gate_sens3  gate_skip1  gate_strict1  gate_stride  guard  guard2  half1
head1  liveref  long  mix2  mix3  mri_long  mri_short  odd_packed
odd_split  often_full  often_packed  often_split  park1  park2  pc  pc2
pick1  pl0  pl1  pq0  pq1  pr_off  pr_on  prof
ps0  ps1  quality1  r120  r120b  rows1  rows10  rows11
rows12  rows13  rows2  rows3  rows4  rows5  rows6  rows7
rows8  rows9  scan1  sf  sh_full  sh_packed  sh_split  skip1
smoke27  sparse_0  sparse_1  sparse_2  sparse_3  sparse_5  sparse_6  sparse_7
sparse_8  sparse_9  split2  split3  sq  ss  sweep  table1
table2  table3  table4  table5  table6  table7  tiles  tw_full
tw_packed  tw_split  when_new  when_old  why8
```

</details>

<details>
<summary>DeepSeek 1214 pack work · 456 wave and lane evidence pointers</summary>

Relative to [the swarm tree](/srv/dev-bulk/vj-ds41-swarm). One preferred receipt per matching top-level wave or immediate lane, not a run count. RESULT may be a CPU-only negative. `.` denotes the root. See also `stage3_ds_2a_ragged_kld`, `quality_eval_final`, `eval_baselines_43384b3`, `live_ds41/logs` and the handoffs.

```text
.:
w59_astra_dual/REPORT.md  w59_astra_k7/REPORT.md
w59_astra_w58b/REPORT.md  w59_astra_wob160/REPORT.md
w62_astra_m12_tail/REPORT.md  w63_astra_gu12_v2/REPORT.md
w63_astra_m12_attn/REPORT.md  w64_astra_dual_bw/REPORT.md
w64_sol_csa_woa/REPORT.md  w64_sol_wob_mega/REPORT.md
w65_csa_woa_astra/REPORT.md  w65_dual_astra/REPORT.md
w65_wob_mega_astra/REPORT.md  w66_hc_fn_bf16/REPORT.md
w66_wob_mega_60wg/REPORT.md  w67_raw_k7_bw/REPORT.md
w67_sol_chain_bw/REPORT.md  w67_sol_dual_bw/REPORT.md
w67_wob40_x4_bw/REPORT.md  w68_kv_comp_fuse/REPORT.md
w69_dual_chain_v2/REPORT.md  w69_raw_k7_bw/REPORT.md
w69_sol_csa_woa_bw/REPORT.md  w69_sol_dual_bw/REPORT.md
w69_wob_mega_v2/REPORT.md  w70_opus_aql_launch_collapse/REPORT.md
w70_opus_blindspot_audit/REPORT.md  w70_opus_moe_k7_arch/REPORT.md
w70_sonnet_attn_front_half/REPORT.md  w70_sonnet_hybrid_q2_k5/REPORT.md
w71_sonnet_prefill_kernels/REPORT.md  w72_pi_dspark_turbo/REPORT.md
w72_pi_prefill_m256/REPORT.md  w72_pi_verify_bar0_agent_skipidx/REPORT.md
w73_pi_1m_context_audit/REPORT.md  w73_pi_prefill_decouple_raw/REPORT.md
w73_pi_prefix_cache_12g/REPORT.md  w74_astra_mtp_sidepack_and_verify/REPORT.md
w74_astra_prefill_2500_ced_and_ar/REPORT.md  w74_astra_prefill_true_batched_trunk/REPORT.md
w75_astra_dfly2_and_mtp_accept_boost/REPORT.md  w75_astra_prefill_eliminate_45_fallbacks/REPORT.md
w75_astra_verify_sub14ms_crush/REPORT.md  w75_pi_decouple_raw_rebase/REPORT.md
w76_opus_prefill_2500_gemm_and_ced/REPORT.md  w76_pi_dspark_sub1p5ms_draft/REPORT.md
w76_pi_fix_decouple_wob_and_batch/REPORT.md  w76_pi_verify_moe_sub12ms_kernels/REPORT.md
w77_astra_verify_router_and_hc_50x_kill/REPORT.md  w77_opus_verify_trunk_dense_attn_crush/REPORT.md
w78_astra_prefill_moe_lds_and_gpu_csr/REPORT.md  w79_astra_verify_trunk_40vgpr/REPORT.md
w79_opus_caching_trifecta_hardening/REPORT.md  w79_pi_dspark_suffix_cascade_default/REPORT.md
w79_pi_verify_router_sub0p5ms_and_hc/REPORT.md  w80_helium_dspark_down_and_markov_crush/REPORT.md
w80_helium_verify_quant_and_head/REPORT.md  w80_pi_dspark_down_qb_markov_crush/REPORT.md
w80_pi_verify_moe_fix_status1_and_head/REPORT.md  w81_pi_dspark_gu_attn_woa_crush/REPORT.md
w81_pi_dynamic_draft_depth/REPORT.md  w81_pi_engram_async_split_overlap/REPORT.md
w81_pi_verify_ar_and_w4a8_crush/REPORT.md  w81_pi_verify_hc6_router_sub1ms/REPORT.md
w81_pi_verify_woa_chain_attn_crush/REPORT.md  w83_astra_dspark_sub1p5ms/RESULT.md
w83_opus_prefix_restore_parity/RESULT.md  w83_opus_verify_launch_collapse/RESULT.md
w84_ds_laneA_warm_gather/RESULT.md  w84_ds_laneB_macro_router_pmc/RESULT.md
w84_ds_laneC_woa_dense_fusion/RESULT.md  w84_ds_laneD_ar_combine_spinfree/RESULT.md
w84_ds_laneF_depth_gov_m12_suffix/RESULT.md  w85_astra_fix_laneF_k0_parity/RESULT.md
w85_ds_fix_prefix_65536/RESULT.md  w86_ds_prefill_and_defaults/RESULT.md
w87_astra_1_flat_macro_fusion/RESULT.md  w87_astra_2_verify_bar0_overlap/RESULT.md
w87_astra_3_m2_lean_verify/RESULT.md  w87_astra_4_tree_top2_prose/RESULT.md
w87_astra_6_suffix_splice_and_shortlist/RESULT.md  w87_ds_dspark_opt/RESULT.md
w87_ds_m12_fused/RESULT.md  w87_ds_mri_walls/RESULT.md
w87_opus_parity_and_k0/RESULT.md  w88_ds_dynamic_shortlist/RESULT.md
w88_ds_k0_fast_raw_spine/RESULT.md  w88_ds_pmc_gu_roofline/RESULT.md
w88_live_m12_hotswap/client.log  w88_opus_m12_fused_unblock/RESULT.md
w88_opus_tree_verify_wire/RESULT.md  w88_opus_verify_raw_fusion/RESULT.md
w88_pi_astra_1_dspark_sub1p5ms/RESULT.md  w88_pi_astra_2_verify_dense_v5_roofline/RESULT.md
w88_pi_astra_3_pmc_gu_down_vnext/RESULT.md  w88_sonnet_woa_lds/RESULT.md
w89_astra_1_fuse_hc_router_pre/RESULT.md  w89_astra_2_fuse_combine_rms_quant/RESULT.md
w89_astra_3_zero_host_pcie_overhead/RESULT.md  w89_astra_4_m12_parity_and_2x_speed/RESULT.md
w89_astra_5_dspark_early_exit_and_1ms/RESULT.md  w89_live_big_stack/client.log
w89_live_hotswap_ab/client.log  w89_live_mega_v4/client.log
w90_astra_10_dyn_shortlist_fix_and_ngram/RESULT.md  w90_astra_11_m1_k0_raw_spine_fast/RESULT.md
w90_astra_6_bar0_skew_and_wob_ar_v7/RESULT.md  w90_astra_7_macro_attn_and_chain_fuse/RESULT.md
w90_astra_8_dense_v5_pair_and_w4a8_roofline/RESULT.md  w90_astra_9_verify_m2_m3_ultra_lean/RESULT.md
w90_live_full_mri/client.log  w91_astra_12_m12_400toks_crush/RESULT.md
w91_astra_13_combine_rq_and_moe_prep_m12/RESULT.md  w91_astra_14_prose_accept_091_audit/RESULT.md
w91_live_clean_verify/client.log  w91_live_combine_m12/client.log
w91_live_ultra_stack/client.log  w92_astra_fix_m1_k0_status2/RESULT.md
w92_astra_m12_wob_ar_fuse/RESULT.md  w92_astra_pmc_gu_down_v2/RESULT.md
w92_astra_rebase_m1_k0/RESULT.md  w92_astra_rebase_tree_verify/RESULT.md
w92_live_m1k0_tree/client.log  w92_live_tree_pmcv2/client.log
w93_astra_1_kill_pre6_pre12/RESULT.md  w93_astra_2_m1_k0_9ms_prose_floor/RESULT.md
w93_astra_3_fast_tree_verify/RESULT.md  w93_astra_4_head_and_seed_m12_singlepass/RESULT.md
w93_live_all_winners/client.log  w93_live_fast_tree_m12/client.log
w94_astra_1_kill_engram_gather_5ms/RESULT.md  w94_astra_2_dspark_v4_accept_fix_1ms/RESULT.md
w94_astra_3_m1_m2_verify_to_10ms/RESULT.md  w94_astra_4_m12_300toks_pmc_router/RESULT.md
w94_final_zero_flag_cert/client.log  w94_live_grand_finale/client.log
w94_live_superstack/client.log
lanes:
opus-ds41-l0-parity-bug/REPORT.md  s0a-port-ds41-v25/REPORT.md
s0b-pack-vm-binder/REPORT.md  s0c-dspark-golden-lower/REPORT.md
s0d-w30-w31-gate-bench/REPORT.md  s0e-twin-and-mini13-repack/REPORT.md
s0f-frspec-ds41-table/REPORT.md  s0g-dpp-router-384/REPORT.md
s0h-strict-gate-and-preflight/REPORT.md  sonnet-bar0-sharding-wiring/REPORT.md
sonnet-complete-k7-binder-v2/REPORT.md  sonnet-trunk-integrate-binder/REPORT.md
sonnet-wire-csa-engram-s0h/REPORT.md  sonnet-wire-k7-and-dpp-router/REPORT.md
sonnet-wire-trunk-gemv-and-woa/REPORT.md  w1-ds41-csa-kernel/REPORT.md
w1-ds41-engram-op/REPORT.md  w1-dspark-verify-m4-m6/REPORT.md
w1-moe-k7-q3-opus-spec/REPORT.md  w1-prefill-and-splitkv-port/REPORT.md
w2-csa-splitkv-wire/REPORT.md  w2-dspark-m6-wire/REPORT.md
w2-fast-rms-quant/REPORT.md  w2-fast-router-gemv/REPORT.md
w2-prefill-suite-wire/REPORT.md  w2-strict-gate-hardening/REPORT.md
w3-aql-chunked-submit/REPORT.md  w3-fast-hc-pre-240wg/REPORT.md
w3-fast-k7-moe-a/REPORT.md  w3-fast-k7-moe-b/REPORT.md
w3-fuse-rope-tail/REPORT.md  w3-shard-woa-tp3/REPORT.md
w4-aql-prebaked-replay/REPORT.md  w4-fuse-bf16-ring-fp4/REPORT.md
w4-fuse-k7-down-hc-post/REPORT.md  w4-fuse-qkv-rms-pair/REPORT.md
w5-csa-attn-splitkv-fast/REPORT.md  w5-ds41-batched-verify-cascade/REPORT.md
w5-fast-lm-head-w4/REPORT.md  w5-wob-trunk-and-woa37v/REPORT.md
w55a-sol-csa/RESULT.md  w55b-sol-dual/RESULT.md
w55c-sol-chain/RESULT.md  w55d-raw-moe/RESULT.md
w55e-max-experts/RESULT.md  w55f-wob-mega-fuse/RESULT.md
w55g-indexer-fuse/RESULT.md  w55h-sol-csa-cleanslate/RESULT.md
w56a-wob-mega-ilp/RESULT.md  w56b-csa-woa-fuse/RESULT.md
w56c-wob-mega-64tile/RESULT.md  w56d-verify-m12-mri/RESULT.md
w57a-verify-down-v5-bc/RESULT.md  w57b-verify-gu-m12-collapse/RESULT.md
w57c-verify-hc-dense-opt/RESULT.md  w58a-raw-moe-gu-down-fuse/RESULT.md
w58b-sol-dual-chain-fuse/RESULT.md  w6-ds41-batched-prefill-runner/REPORT.md
w6-zero-sync-tag-mri/REPORT.md
s3_lanes:
s3_astra_calib_corpus_500k/RESULT.md  s3_astra_dspark_q2_audit/RESULT.md
s3_astra_fast_kld_proxy/RESULT.md  s3_astra_kllora_trainer/RESULT.md
s3_astra_math_iq_gainback/RESULT.md  s3_astra_niah_and_eval_runner/RESULT.md
s3_astra_teacher_capture_builder/RESULT.md  s3_astra_vram_and_score/RESULT.md
s3_lanes_audit:
s3_astra_audit_fast_head_presence_seam/RESULT.md  s3_astra_audit_merge_all_patches/RESULT.md
s3_lanes_f2:
s3_astra_f2_certified_head_rescan/RESULT.md  s3_astra_f2_cone_with_cache_and_dspark/RESULT.md
s3_astra_f2_cooperate_quiesce_and_loop_f8/RESULT.md  s3_astra_f2_dual_plan_engine/RESULT.md
s3_astra_f2_w4_scale_only_kd/RESULT.md
s3_lanes_fast:
s3_astra_fast_1m_vram_exact_sizer/RESULT.md  s3_astra_fast_200toks_prose_mtp/RESULT.md
s3_astra_fast_ced_prefill_cone/RESULT.md  s3_astra_fast_dspark_rollout_kd/RESULT.md
s3_astra_fast_fitq_format_spec_fetch/RESULT.md  s3_astra_fast_fitq_opt_audit/RESULT.md
s3_astra_fast_idle_reanchor_design/RESULT.md  s3_astra_fast_mtp_keep44_packer/RESULT.md
s3_astra_fast_raw_step_true_9ms/RESULT.md  s3_astra_fast_raw_submit_dirty_patch/RESULT.md
s3_astra_fast_reap_hope_hook/RESULT.md  s3_astra_fast_reap_mtp_44_selector/RESULT.md
s3_astra_fast_sampled_spec_verify/RESULT.md  s3_astra_fast_sampled_spec_wire/RESULT.md
s3_astra_fast_stage3_master_runner/RESULT.md  s3_astra_fast_zero_flag_defaults_audit/RESULT.md
s3_lanes_hi:
s3_astra_hi_d2quant_piso_packer/RESULT.md  s3_astra_hi_kllora_upgrade/RESULT.md
s3_astra_hi_loop_guard_and_router_audit/RESULT.md  s3_astra_hi_p35_fitq_gfx906_kernel/RESULT.md
s3_astra_hi_p35_raq_mla_and_g128_gu/RESULT.md  s3_astra_hi_p3b_qronos_ewu/RESULT.md
s3_astra_hi_prose_raw_floor/RESULT.md  s3_astra_hi_q3_g128_and_mixed_precision/RESULT.md
s3_astra_hi_q3_global_scale_refit/RESULT.md  s3_astra_hi_reap_real_saliency/RESULT.md
s3_astra_hi_spare_hope_superexperts/RESULT.md  s3_astra_hi_think_prefix_anchors/RESULT.md
s3_astra_hi_vram_free_more_experts/RESULT.md
s3_lanes_w10:
w10_astra_hi_b1_hybrid_round_policy/RESULT.md  w10_astra_hi_b2_verify_batched_engram_gather/RESULT.md
w10_astra_hi_b3_prompt_seed_batch/RESULT.md  w10_astra_hi_b4_seeded_raw_fast_replay/RESULT.md
w10_astra_hi_gpu_crash_forensics_and_hardening/RESULT.md
s3_lanes_w11:
w11_astra_hi_t01_exact_rank_ledger/RESULT.md  w11_astra_hi_t03_real_reroute_pareto_solver/RESULT.md
w11_astra_hi_t05_packer_overlay_dir/RESULT.md  w11_astra_hi_t06_unified_kl_healing_runner/RESULT.md
w11_astra_hi_t08_fitq_device_chain_kernel/RESULT.md
s3_lanes_w12:
w12_astra_fast_daily_driver_launcher_and_redraw/RESULT.md  w12_astra_fast_live_telemetry_status_ui/RESULT.md
w12_astra_hi_b5_zero_lock_cache_and_b6_slot_guard/RESULT.md  w12_astra_hi_dsml_tools_and_think_sse/RESULT.md
s3_lanes_w13:
w13_1_reap_resume_and_teacher16/RESULT.md  w13_2_full_mri_cert_runner/RESULT.md
w13_3_fitq_t3_runtime_wiring/RESULT.md  w13_4_prose_150_mtp_audit/RESULT.md
s3_lanes_w14:
w14_1_build_and_mri_alias_fix/RESULT.md  w14_2_mxfp4_ikey_tree_score_twin/RESULT.md
w14_4_prose_verify_m2_collapse/RESULT.md
s3_lanes_w15:
w15_1_m2_545_pkt_mri_killer/RESULT.md  w15_2_engram_cold_prose_overlap/RESULT.md
w15_3_dspark_2p45ms_collapse/RESULT.md  w15_4_mri_board_and_fast_ab/RESULT.md
w15_5_recipe_e_pack_and_heal_runbook/RESULT.md
s3_lanes_w16:
w16_1_giga_fitq_6248_audit/RESULT.md  w16_2_pi_harness_daily_ready/RESULT.md
w16_3_full_tree_regression_audit/RESULT.md  w16_4_giga_live_cert_script/RESULT.md
s3_lanes_w17:
w17_1_card0_new_hsaco_microbench/RESULT.md  w17_2_fitq_t3_batched_verify_m12/RESULT.md
w17_3_fitq_t3_packer_avx2_speedup/RESULT.md
s3_lanes_w18:
w18_1_fitq_t3_5x_bw_rewrite/RESULT.md
s3_lanes_w19:
w19_1_fitq_t3_fused_gu_swiglu/RESULT.md  w19_2_fitq_verify_m12_coalesced_opt/RESULT.md
w19_3_macro_router_3p86ms_killer/RESULT.md  w19_4_dspark_sub1p5ms_attack/RESULT.md
w19_5_giga_iq_downproj_hessian_and_arch_d2/RESULT.md
s3_lanes_w20:
w20_01_raw_m1_and_fitq_m1_spine/RESULT.md  w20_02_verify_wob_ar_v6_3p81ms/RESULT.md
w20_03_verify_csa_and_woa_6p18ms/RESULT.md  w20_04_verify_pmc_gu12_down12_15p5ms/RESULT.md
w20_05_host_loop_submit_expansion_overhead/RESULT.md  w20_06_engram_iouring_lru_cold_miss/RESULT.md
w20_07_dspark_tail_and_prose_policy/RESULT.md  w20_08_prefill_prefix_cache_1m_ttft/RESULT.md
w20_09_vram_arena_1m_margin_reclaim/RESULT.md  w20_10_server_pi_sse_http_efficiency/RESULT.md
s3_lanes_w21:
w21_01_gpu_fitq_t3_packer_accel/RESULT.md  w21_02_stage3b_gpu_healing_fast_runner/RESULT.md
s3_lanes_w22:
w22_01_sol_dual_raw_m1_speedup/RESULT.md  w22_02_verify_csa_splitkv_3p2ms_opt/RESULT.md
w22_03_verify_pmc_down12_5p9ms_opt/RESULT.md  w22_04_prefix_cache_1m_o1_save_chunk/RESULT.md
w22_05_stage3b_windows_and_eval50/RESULT.md
s3_lanes_w23:
w23_01_mri_expansion_2p4ms_kill/RESULT.md  w23_02_mri_submit_0p9ms_kill/RESULT.md
w23_03_mri_engram_gather_3p36ms_kill/RESULT.md  w23_04_mri_residual_1p1ms_and_dspark_glue/RESULT.md
w23_05_prose_115_to_150_policy_audit/RESULT.md  w23_06_run03_gpu0_fault_forensic_fix/RESULT.md
w23_07_verify_m3_m4_m6_gpu_wait_opt/RESULT.md  w23_08_resumable_fitq_gpu_packer/RESULT.md
w23_09_safe_flag_ab_promoter/SCOREBOARD.md  w23_10_tonight_finish_and_pi_e2e/RESULT.md
w23_11_giga_fitq_stage3b_gpu_healer/RESULT.md  w23_12_giga_fitq_1m_m12_live_preflight_audit/RESULT.md
s3_lanes_w24:
w24_01_daily_driver_and_m2_migrate/RESULT.md  w24_02_github_deploy_hygiene_audit/RESULT.md
w24_03_readme_and_full_recipe_docs/RESULT.md  w24_04_eval50_and_stage3b_runner/RESULT.md
w24_05_handoff_docs_skills_sync/RESULT.md  w24_06_disk_cleanup_and_reclaim/RESULT.md
s3_lanes_w25:
w25_01_bundle_skills_into_vj/RESULT.md  w25_02_bundle_mri_stage3_infra_into_vj/RESULT.md
w25_03_consolidate_5_parent_skills/RESULT.md
s3_lanes_w26:
w26_01_fitq_m12_verify_parity_and_speed/RESULT.md  w26_02_fitq_prefill_speedup/RESULT.md
w26_03_fitq_m12_gu_opt/RESULT.md  w26_04_fitq_m12_down_opt/RESULT.md
w26_05_fitq_m1_decode_opt/RESULT.md  w26_06_prose_accept_forensics/RESULT.md
w26_07_gather_and_dspark_latency/RESULT.md  w26_08_verify_fast_submit_and_flags/RESULT.md
w26_09_ragged_router_speed/RESULT.md  w26_10_fast_dspark_kd_align/RESULT.md
s3_lanes_w27:
run11_giga_fitq_w27_turbo_1m_m12/SCOREBOARD.md  run12_recipe_e_w27_turbo_1m_m12/SCOREBOARD.md
w27_01_fitq_shared_w4_batched/RESULT.md  w27_02_fitq_m12_gu_swiglu_fuse/RESULT.md
w27_03_trunk_m12_verify_opt/RESULT.md  w27_04_dspark_drafter_hyperopt/RESULT.md
w27_05_prose_tree_symbols_and_gov/RESULT.md  w27_06_raw_m1_spine_hyperopt/RESULT.md
w27_07_code_mtp_engram_overlap/RESULT.md  w27_08_router_onepass_m12_6wave/RESULT.md
s3_lanes_w28:
w28_01_fitq_gu_m_pipeline/RESULT.md  w28_02_fitq_down_m_singlepass/RESULT.md
w28_03_router_m12_collapse/RESULT.md  w28_04_fitq_shared_w4_collapse/RESULT.md
w28_05_trunk_wob_dense_head_m12/RESULT.md  w28_06_raw_m1_fitq_and_prose_tree/RESULT.md
s3_lanes_w29:
w29_01_woa_v3_m12_crush/RESULT.md  w29_02_macro_attn_and_chain/RESULT.md
w29_03_moe_prep_pmc_hc_ar_post/RESULT.md  w29_04_dspark_v5_sub1_5ms/RESULT.md
w29_05_astra_wob_v7_and_dense_v5/RESULT.md  w29_06_astra_head_batch_m12_and_m4/RESULT.md
w29_07_astra_fitq_gu_m_multi_v2/RESULT.md  w29_08_astra_fitq_glue_collapse/RESULT.md
w29_09_astra_raw_m1_fitq_120toks/RESULT.md  w29_10_astra_prose_tree_and_engram_async/RESULT.md
s3_lanes_w30:
w30_01_astra_csa_splitkv_and_reduce/RESULT.md  w30_02_astra_fitq_shared_combine_v2/RESULT.md
w30_03_astra_wob_ar_v6_crush/RESULT.md  w30_04_astra_woa_v3_m12_and_dense_v5/RESULT.md
w30_05_astra_raw_m1_ragged_sol_mega_120toks/RESULT.md  w30_06_astra_prose_200toks_tree_unlock/RESULT.md
w30_07_astra_whole_build_10x_audit/RESULT.md
s3_lanes_w31:
w31_01_astra_aql_concurrent_shared_routed/RESULT.md  w31_02_astra_fuse_fitq_groups_into_router/RESULT.md
w31_03_astra_fuse_act_bridge_w4_pack_into_moe_prep/RESULT.md  w31_04_astra_fuse_w4_act_and_gu_bridge/RESULT.md
s3_lanes_w32:
w32_01_astra_signed_fitq_acceptmoe_coprune/RESULT.md  w32_02_astra_raw_m1_ffn_boundary_to_next/RESULT.md
w32_03_astra_raw_m1_aql_concurrent_shared_routed/RESULT.md  w32_04_astra_raw_m1_fuse_fitq_glue/RESULT.md
w32_05_astra_raw_m1_120toks_gap_audit_and_kd_fuse/RESULT.md
s3_lanes_w33:
w33_01_astra_mtp_delete_gu_bridge_m/RESULT.md  w33_02_astra_mtp_delete_w4_act_fuse_shared/RESULT.md
w33_03_astra_dspark_draft_overlay_and_latency/RESULT.md
s3_lanes_w35:
w35_01_astra_compose_router_groups_aql_coprune/RESULT.md  w35_02_astra_verify_t3_gu_and_down_m12_crush/RESULT.md
w35_03_astra_raw_m1_fuse_gu_shared_and_stage0/RESULT.md
s3_lanes_w36:
w36_01_astra_lane_a_verify_trunk_sol_part1/RESULT.md  w36_02_astra_lane_a_verify_wob_ar_moe_prep_fuse/RESULT.md
w36_03_astra_lane_d_m5_m6_code_tier_crush/RESULT.md  w36_04_astra_lane_b_prompt_seed_prefill_2x/RESULT.md
w36_05_astra_fix_w26_10_layer22_nan/RESULT.md  w36_06_astra_lane_c_fitq_fast_prefill_b128/RESULT.md
s3_lanes_w37:
w37_01_bar0_int8_wire/RESULT.md  w37_02_dspark_dyn_shortlist_and_kd/RESULT.md
w37_03_persistent_trunk_megakernel/RESULT.md  w37_04_grouped_gemm_prefill_b256/RESULT.md
w37_05_hybrid_tp3_ep3_moe/RESULT.md  w37_06_gpu_kapatch_async_spec/RESULT.md
w37_07_continuous_batching_slots/RESULT.md
s3_lanes_w37_fix:
astra_r1_u1_u3/REPORT.md  astra_r1_u2_m12_tree/REPORT.md
astra_r1_u2_u6/REPORT.md  astra_r1_u4/REPORT.md
astra_r1_u5/REPORT.md  astra_r1_u7_p1/REPORT.md
astra_r2_u1_u3/REPORT.md  astra_r2_u2_dyn/REPORT.md
astra_r2_u2_u6/REPORT.md  astra_r2_u5/REPORT.md
astra_r2_u7_p1/REPORT.md  astra_r3_u1/REPORT.md
astra_r3_u2_dyn/REPORT.md  astra_r3_u5/REPORT.md
astra_r3_u6_chain/REPORT.md  astra_r4_u6/REPORT.md
astra_u2_dyn_multiturn/REPORT.md  astra_u2_m12_tree/REPORT.md
u4_wob_int8/REPORT.md  u5_ep3_moe/REPORT.md
u6_kapatch_async/REPORT.md
s3_lanes_w38:
astra_diag_ep3_and_m12_step/REPORT.md  astra_diag_prefill_v2_sha/REPORT.md
astra_diag_raw_m1_tag_mri/REPORT.md  astra_fix_aa829f5_p1s/REPORT.md
astra_fix_kapatch_pos73/REPORT.md  astra_fix_kd_gpu_trainer/REPORT.md
astra_fix_multislot_offby1/REPORT.md  astra_fix_p0_multislot_cache/REPORT.md
astra_fix_p1_bar0_i8_ep3/REPORT.md  astra_fix_p1_kfd_engram/REPORT.md
astra_fix_p2_u2_policy/REPORT.md  astra_fix_pos512_score_grid/REPORT.md
astra_fix_prefill_v2_isc_stride/REPORT.md  astra_fix_u1_pre_speed/REPORT.md
astra_fix_u1_trunk_mega_speed/REPORT.md  astra_prep_gate3_multislot_harness/REPORT.md
astra_r2_w38_card0_screens/REPORT.md  astra_r2_w38_forensic_timeout_guard/REPORT.md
astra_w38_card0_raw_down/REPORT.md  astra_w38_card0_screens/REPORT.md
astra_w38_forensic_timeout_guard/REPORT.md  astra_w38_multislot_spec/REPORT.md
astra_w38_raw_down_h128/REPORT.md
s3_lanes_w4:
w4_astra_fast_1m_pack_and_cert_orchestrator/RESULT.md  w4_astra_fast_reap_mtp_verify_and_dspark_plan/RESULT.md
w4_astra_hi_f3_list_rescore_kernel/RESULT.md  w4_astra_hi_fitq_encoder_and_packer/RESULT.md
w4_astra_hi_zero_flag_defaults_clean/RESULT.md
s3_lanes_w5:
w5_astra_fast_spec_engram_async_prefetch/RESULT.md  w5_astra_fast_super_expert_and_engram_audit/RESULT.md
w5_astra_hi_d2quant_dsq_packer_integration/RESULT.md  w5_astra_hi_mtp_sharded_trunk_vram/RESULT.md
w5_astra_hi_qronos_packer_integration/RESULT.md
s3_lanes_w6:
w6_astra_fast_protected_lru_prefix_cache/RESULT.md  w6_astra_fast_stochastic_dspark_drafting/RESULT.md
s3_lanes_w7:
w7_astra_fast_hessian_shrinkage_hook/RESULT.md  w7_astra_hi_f3_rescan_engine_wire/RESULT.md
w7_astra_hi_fitq_runtime_loader_contract/RESULT.md  w7_astra_hi_verify_moe_trunc_mask/RESULT.md
s3_lanes_w8:
w8_astra_hi_hybrid_mtp_multi_step_stochastic_and_tree/RESULT.md  w8_astra_hi_mtp_verify_and_dspark_micro_opt/RESULT.md
w8_astra_hi_optep_ewu_plus_qronos_full_pipeline/RESULT.md
s3_lanes_w9:
w9_astra_fast_fable_b6_x3_b2_x1_fixes/RESULT.md  w9_astra_fast_fix_hsaco_manifest_and_strict_gate/RESULT.md
w9_astra_fast_fix_recipe_e_orchestrator_v2/RESULT.md  w9_astra_hi_fitq_hessian_trellis_encoder/RESULT.md
w9_astra_hi_fitq_t3_activation_bridge_kernel/RESULT.md
```

</details>
