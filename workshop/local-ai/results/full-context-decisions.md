# Full-context decisions: engine, model, levers and run order (2026-11-08)

**Goal (user, 2026-11-08):** run Qwen3.8-Flash-Next at full context (262,144 tokens) with the highest
intelligence and the highest speed this box can reach, by every lever we control.
Hardware: one MI50 32 GB (gfx906), an RTX 3070 8 GB, a Threadripper 1920X (Zen 1, no AVX-512),
62.7 GiB RAM. Standing policy: 100 W cap.

**Method.** This document was written after a full read of `results/research-log-mi50.md` (Q1–Q249),
`results/community-mi50-corpus.md` (Parts 1–19), `results/mi50-findings-digest.md`,
`results/findings-rollup.md` (F1–F70), `FINDINGS.md`, `GOAL.md`, `NOTES.md`, `results/benchmarks.md`,
`results/research-loop.md` and `~/.omp/handoffs/2026-11-08-strata-engine-research.md`. Every claim
cites one of those sources.

**Citation key.**
- `Qn` = research-log query block. `Fn` = findings-rollup entry.
- `corpus §n` = community-corpus section.
- `bench:<section>` = a `results/benchmarks.md` heading. `FINDINGS:<section>` = a `FINDINGS.md` heading.
- `handoff §n` = section of the strata-engine-research handoff.

**Evidence labels.**
- **measured-here**: our box, our harness.
- **measured-elsewhere**: another operator's rig.
- **inference**: arithmetic or reasoning on cited numbers.

Nothing in this document is a new measurement.

---

## 1. Decisions

| # | Decision | What it changes |
|---|---|---|
| D1 | **Strata is the full-context engine.** llama.cpp becomes the measured fallback and the mixed-vendor path. | Replaces the "stay on llama.cpp" verdict (`FINDINGS:Lever status`, engine-advisor row) and "park Strata until card #2" (corpus §41, digest plan step 1) **for the 262K workload only**. |
| D2 | ~~**Run two model arms: IQ3_XXS (most capable) and Coder IQ1_M (fully resident, fastest).**~~ **Superseded 2026-11-08 late by the user's decision:** the two arms are **ISTA Coder IQ1_M** (speed) and **Unsloth UD-IQ2_XS v3.1** (general), both user-selectable; IQ3_XXS is dropped; Q2_0 stays the control (Q255–Q260; handoff `2026-11-08-unsloth-strata-quant-selection.md`). | Replaces "[quote removed]" (corpus §82b) and "[quote removed]" (corpus §42). |
| D3 | **Keep 100 W.** Power is not a speed lever on this card. | Retires handoff §19's "100 W is the largest unexplained gap", already self-corrected in handoff §24. |
| D4 | ~~**Start from the prebuilt `xxdoman/strata-mi50:0.2.9` image.**~~ **Superseded:** a source-built Strata **0.2.12** for gfx906 runs in the 6.4.4 container and measured 35.4–37.7 t/s on Q2_0 (`bench:Strata 0.2.12 native engine on gfx906`). The 0.2.9 image cannot load Unsloth v3.1 files: they need the Q5_0 expert format from 0.2.11 (Q257). | Orders the work so that build failures cannot block the first number (Q249). |
| D5 | **Use the measurement protocol in §6 for every arm.** Without it the numbers are not comparable. | Adds Strata-specific gates to `scripts/ab_compare.py`-style practice. |

---

## 2. Why Strata for full context (D1)

### 2.1 Measured here: llama.cpp is strong at 68K and expensive at 262K

- **Best measured config** (`bench:MTP n-max 3 at 68K`, `FINDINGS:Current best configuration`):
  - 68K populated context, 100 W, MTP n-max 3.
  - Decode **27.3–30.1 t/s**, prefill **218–220 t/s**.
  - The card has **8 MiB VRAM spare** (corpus §86).
- **Reaching 262K on llama.cpp:**
  - The KV cache must displace about 9 expert layers to the CPU (`-ncmoe 15` with MTP).
  - Estimated decode cost **−14…27 %** (corpus §87; digest "Full-context envelope"). *Inference.*
  - A full 262K prefill takes **~20 min** at 218 t/s (corpus §90).
  - Without moving any context out of VRAM, our llama.cpp at 262K is therefore **~22–25 t/s**. *Inference.*
- **What would close the gap on llama.cpp:**
  - Keeping only a 32K window of the KV in VRAM (KVMem principle, F56/F58) would avoid the `-ncmoe` cost.
  - That fork is **unverified for `qwen4exp`** (F56), so it is a lead, not a plan.

### 2.2 Measured elsewhere: Strata's single-MI50 decode stays flat with depth

| Rig | Decode t/s | Source |
|---|---|---|
| 1× MI50 32 GB, IQ2_XS, 61.5 GiB RAM, engine 0.1.38 | 36.0 / 34.0 / 33.5 at 4K / 32K / 128K | Q193 |
| **1× MI50 alone** decoding (3070 idle), IQ3_S, 96 GB RAM, 170 W | **40.0 / 43.2 / 38.0 / 35.7** at 4K / 16K / 64K / 258K | Q172 (PR #4819) |
| 1× MI50 32 GB, IQ2_XS, 4K | 42.5 (was 32.4 on the pre-fix build) | Q170 |
| 1× MI50 32 GB, IQ3_XXS, 32K, engine 0.1.35 | 32.4 | Q208 row 6 |
| 1× MI50 **16 GB**, IQ3_S, engine 0.1.46 | 47.5 short / 49.1 at 31K | Q209 |

**Prefill on our own box: Strata 347.7 t/s vs llama.cpp ~180 t/s instantaneous** at 68K
(`bench:Strata 68K depth run`). This is **measured-here**, and it shortens a 262K fill by roughly 40 %.

### 2.3 Why our own Strata run (20.6 t/s at 68K) does not decide the question

The local trial (`bench:Native Strata engine trial`, `bench:Strata 68K depth run`; log
`results/strata-68k.log` reports engine 0.1.46) ran with five handicaps the research shows are each
material:

1. **CLI `strata generate`, not serve mode.**
   - A cold CLI run paid a 160 s lock and fell to 2.88 t/s versus 16.5–23.2 in serve mode (Q225).
   - A cold engine deflates throughput **3–5×** (Q237).
2. **Packed with `--compat-bf16`** (`bench:Native Strata engine trial`, pack line).
   - `iq_pack.py` states that GSQ-RCO files already store the small projections correctly.
   - The flag only adds BF16 rounding (Q243).
3. **No `--resident-budget-gib`.**
   - This flag alone measured **13.4 → 33.8 t/s** on our card class (Q223).
4. **Q2_0 at 73 % residency** (18,000 of 24,576 slots), and the verify path still paid about one CPU
   expert per layer (`bench:Strata + MTP drafter, 8K`).
5. **No gfx906 switches.** gfx906 gets no tuned defaults (Q247, Q248), and the existing switches are
   worth +12 % (Q244).

The run proved that Strata builds and runs correctly on this box. It did not measure Strata's
performance. The verdict "single-card Strata is −21 %" (digest levers table; corpus §41) is therefore
**not a fair engine comparison** and is superseded by this section until a fair arm runs.

### 2.4 Strata keeps winning in the published engine comparisons

- **Same machines, Strata vs llama.cpp:**
  - 2× MI50 16 GB: 26.9 vs 45.7–59.3 t/s (Q194, Q221, Q229).
  - RTX 5070: 13.8 vs 62 t/s (Q185).
  - 4× MI50, furnace llama.cpp vs Strata `int6`: decode 62 vs 125 t/s, prefill about equal (Q238).
- **The silicon limit applies to every engine:** Q197 attributes the MI50's deficit against an
  RTX 5070 to dp4a-only integer compute. Strata removes the depth penalty; it does not remove the
  silicon penalty.
- **vLLM stays out of scope for this model:**
  - The archived fork says MoE is "significantly slow… not recommended" (Q242).
  - The maintained `ttdxq` fork was built but never run on our model (corpus Part 7;
    `~/.omp/reports/2026-11-08T16-30-vllmtrial-gfx906-build.md`). It stays an open validation, not a
    candidate.

**Change:** Strata is the plan for 128K–262K. llama.cpp remains the production server below ~70K until a
fair Strata arm beats it at matched depth.

---

## 3. Which models, for intelligence and speed (D2)

| Model | Quality (publisher) | Residency on our card | RAM fit | Role |
|---|---|---|---|---|
| Q2_0 (have) | LCB-v6 81.14, task avg 89.07; 2.40 bpw | partial (34 GB experts) | fits | control |
| **IQ3_XXS** (download in progress) | **LCB-v6 86.29, task avg 92.57; 3.00 bpw; "matches the base model on AIME25"** | partial (43 GB experts) | experts 43 + 10 = 53 GB, fits | **highest-intelligence arm** |
| **Coder IQ1_M** | **SWE-bench Verified 79.20 (95.7 % of base), LCB-v6 87.43 (100 %)**, at xhigh effort | **full: 12,288 experts, 25.1 GB pack** | small | **speed arm, code-first** |
| IQ3_S | best quant in the publisher's table | partial (~50 GB experts) | feasible only with `--resident-budget-gib` | optional third arm |
| **UD-IQ2_XS v3.1** (Unsloth, added 2026-11-08 late) | Vendor: "[quote removed]" (Unsloth chart, #5297); independent KLD on the dense 27B favours UD at equal bytes (Q260) | partial (47.0 GB without n-gram) | with `--resident-budget-gib` | **general arm (user choice)** |

**Sources:** FINDINGS §5 (IQ3_XXS vs Q2_0 scores); Q188 (bpw, AIME25); Q227 (Coder card, file sizes);
Q240 (fit rule "experts + ~10 GB"); Q216 (setup menu sizes).

### Reasoning

- **IQ3_XXS is the most capable model reachable without new hardware.**
  - "IQ3_XXS RAM-blocked" (corpus §42) assumed the whole 75.8 GB pack must sit in RAM.
  - The fit rule (Q240) and `--resident-budget-gib` (Q229) show only the experts the GPU does not hold
    need RAM. The 28.8 GB n-gram table stays on the SSD (Q241, Q243).
- **The Coder is the only full-residency option on one 32 GB card** (Q207, Q221, Q228).
  - Full residency is what produced every published row above ~45 t/s on gfx906:
    50.1 / 47.8 / 45.7 (Q221); 57.7–59.3 (Q229); 49.4 on 48 GB (Q204, Q206).
  - A 32 GB Arc card holding all Coder experts did 66.6 t/s at 128K and 55.9 t/s at 256K (Q203).
- **Code quality of the two arms** (*inference*):
  - The Coder's LiveCodeBench (87.43) is at or above IQ3_XXS's (86.29). The two tables may not share a
    harness, so this is not established.
  - Outside code the Coder is explicitly weaker: "for general-purpose use, the unpruned GSQ-RCO releases
    are the appropriate choice" (Q227, Q240).
  - Hence two arms, not one winner.
- **IQ3_S is not RAM-blocked under `--resident-budget-gib`.**
  - #4159 ran IQ3_S on a **62 GB-RAM, 16 GB MI50** at 44.1 t/s short and 30.7–31.1 t/s at 118K, with
    `--resident-budget-gib 41` (Q169, Q211).
  - The "fails at 64 GB" reports (#4116, Q39; corpus §77 C5) are full-RAM arena mode.
  - This **corrects** the digest/corpus "IQ3_S blocked" line.
- **Coder quality conflict, held open:** the model card says 79.20 / 87.43; Strata's MODELS.md says
  "91 % / 99 %" (Q240). Quote the card.

**Change:** IQ3_XXS and the Coder become the two first-class arms. Q2_0 drops to control.

---

## 4. Power, clocks, cooling (D3)

| Claim | Evidence | Verdict |
|---|---|---|
| Decode tracks the power cap | measured-here matched series 100 / 150 / 225 W → **29.10 / 30.29 / 29.54 t/s**; prefill flat (`FINDINGS:Thermal-free ceiling`) | **No.** Flat above 150 W. |
| 130–220 W helps Strata decode | "power limits 130..220 W: about 1 %" on 2× MI50 32 GB (Q244) | **No.** |
| Higher power is sustainable | clock pin at 357 s (125 W), 289 s (150 W), 204–290 s (180 W); only 100 W completed 775 s (GOAL H1; `FINDINGS:Clock-pin stability`) | **No, not without cooling work.** |
| VBIOS ceiling is unknown | `power1_cap_max` reads **225 W** (NOTES Safety; corpus §47; Q64). `--showmaxpower` = 100 W is the runtime cap (Q239) | **Resolved:** 225 W firmware max. |
| HBM overclock +10 % | +10 % claim (Q239, reinstinct) vs forced HBM clock −2.6 t/s (Q244); our memory-controller activity is 7 % (`FINDINGS:Thermal-free ceiling`) | **Skip.** Low expected value. |

**Change:**
- Power and clocks drop out of the speed plan.
- The only power-related upside is VRM or thermal-pad work, worth **≈ +4 % decode** (100 → 150 W,
  FINDINGS) **plus faster long prefills**. Cooling hardware changes need your approval (GOAL approval
  gates); a pad replacement costs $15–20 (Q239).

---

## 5. Lever register

**Status values:**
- *adopt*: use from the first arm.
- *A/B*: one arm, keep only if it wins.
- *later*: needs a baseline first.
- *no*: measured useless or harmful.
- *gated*: needs your approval or money.

### 5.1 Quality / intelligence

| Lever | Expected effect | Source | Status |
|---|---|---|---|
| IQ3_XXS / Coder instead of Q2_0 | see §3 | Q188, Q227 | adopt |
| IQ3_S via `--resident-budget-gib ~41` | best quant; slower (less resident) | Q211 | A/B (after the two main arms) |
| KV `int8` (not `q4_0` / `k8v4`) | KL 0.055 vs 0.130 / 0.104 against FP16 KV | Q211, Q232 | adopt |
| No `k8v4` with KV streaming | degenerate repetition (#1188) | Q189 | adopt (never combine) |
| `STRATA_ROUTE_TAIL_SKIP=0` | tail skip 7: top-1 89.6 %, KL 0.085 | Q210 | adopt (keep 0) |
| Pack without `--compat-bf16` | avoids BF16 rounding on GSQ-RCO files | Q243 | adopt |
| `reasoning_effort` low vs xhigh | 126 vs 117 on 140 questions, 3.4× faster (one source) | Q200 | A/B on our quality harness — the largest possible speed×quality lever if it reproduces |
| Higher-precision n-gram table | IQ4_NL row error 7.60 % vs Q8_0 0.53 % | Q241 | open: the table is read from SSD (`--ple-io direct`), so RAM is not the blocker the handoff cites (§21); whether a Q8_0 table file exists is **unverified** |
| MTP | exact verification, no quality change; speed only | corpus §10, Q241 | adopt |

### 5.2 Strata speed on one card

| Lever | Expected effect | Source | Status |
|---|---|---|---|
| `--resident-budget-gib` (IQ3_XXS ~24–28; Coder small) | 13.4 → 33.8 t/s, zero file reads | Q223, Q229 | adopt |
| `--vram-reserve-mib 1024` | +40 % slots / +10–15 % decode vs 4096; 700 MiB triggered the paging warning | Q210, Q225 | adopt |
| `--kv-streaming on --kv-resident 32768` | 50.9 → 62.6 t/s at 262K (12 GB card); RAM cost ~3.6 GB at 262K | Q192, Q232 | adopt (required for the Coder at 262K) |
| `--kv-grow` (IQ3_XXS only) | makes a 262K start possible on a 32 GB card | Q232 | A/B on IQ3_XXS |
| Whole KV in VRAM instead of streaming | +4–14 % on a 2-card rig; −10 % on one card when it displaces experts | Q190; corpus §76 B13 | no on one card (needs the VRAM the experts use) |
| `STRATA_GFX906_TOPK_SPLIT=1` | top-k kernel 0.324 → 0.118 ms, +4 % decode at 258K, bit-identical | Q169, Q190; corpus §15 | adopt (aimed at full context) |
| `STRATA_HIP_PROMPT_F16=1` + `STRATA_ROCBLAS_TUNING` table | prefill +19.7 % at 4K / +24.2 % at 16K; +27–28 % with F16 on iq2 | Q205, Q206, Q224 | adopt (reorder-level numerics: KL check) |
| `STRATA_PREFILL_CPU_SHARE=auto`, `_MAX=4096` | prefill +27 % at 16K / +29 % at 118K; decode unchanged | Q211, Q220 | adopt (on by default on gfx906 anyway; confirm) |
| `STRATA_PF_MMVQ=1` (threshold 256) | 164-token agent turn −15 %; ≥512 is slower | Q236 | adopt |
| `--prefill 4096`, then 8192 | `auto` re-read 28–45 GB, first token 164–287 s vs 36–38 s; 8192 was the largest historical prefill jump | Q203, Q232 | adopt 4096; A/B 8192 |
| `--prefill auto:16384` (slot borrowing) | +7–10 % on prompts >13K | Q210 | A/B |
| Engine ≥ 0.1.46 | 0.2.9 vs 0.1.41: decode +35–45 %, bit-identical | Q209, Q210 | adopt |
| Six existing gfx906 switches | +12 % long-context decode on stock 0.2.9 | Q244 | later, one at a time: names differ upstream and unknown names are silently ignored (Q245–Q248) |
| `STRATA_EXP_MODE=2`, `STRATA_MMVQ_WAVE=0` | the only gfx906 switches in AMD_HIP.md | Q170, Q246 | A/B first among switches |
| `--draft-vocab en` | ~110 MiB VRAM back, English/code 1–2 % faster | Q231 | adopt |
| `--vision no` | ~865 MiB RAM and CPU threads back | Q233 | adopt |
| `--pool-workers` 11–12 (never 24) | using all SMT threads cost −51 % | Q225 | adopt (default 0 already does this; read the engine's warning) |
| `--drafting mtp`, `--spec 4 --spec-min-p 0.5` | DFlash2 accepted 0 of 126 drafts on gfx906 | Q213, Q223 | adopt |
| `--mtp` off (Coder only) | ~700 more expert slots; matters only if the Coder spills | Q231, Q232 | A/B if spill |
| `STRATA_SPEC_COUPLED` / `GUMBEL` | acceptance 52.8 → 59.9 %, +9 % on one rig, noise on another | Q231 | A/B (watch acceptance) |
| `STRATA_VNNI_TIER=1` | aimed at CPUs without AVX-512-VBMI (ours) | Q213, Q220 | A/B |
| `STRATA_STAGER_SLEEP=1` | CPU 77–90 % → 21–25 %, prompts 5–6 % slower | Q231 | A/B |
| `expert_profile_save`, `make_profile.py --reorder` | carries learned routing; without `--reorder` it is a silent no-op | Q230 | A/B on IQ3_XXS only |
| PR #5361 `int6` branch: prefill GEMM stack, MMVQ-LDS, DPP reductions | 4× MI50: decode 95 → 125, prefill 8K 725 → 1250; bit-checked; 5/8 quality = baseline | Q169, Q234, Q237 | later (source build) |
| `gfx906-home` decode ladder | 51.5 → 82.3 long10k (+60 %, 2 cards); single-card share unknown | Q244 | later |
| `--pipeline-windows 2`, `--trim-stage-weights`, `--prefill-pipe` | +36–39 % decode, prefill ×1.7–2.1 — **two stages only** | Q218, Q237 | no on one card (gated on card #2) |
| `STRATA_ADAPT_OVERLAP=1` | since 0.2.12 needs `--peer-device` | Q213 | no on one card |
| `STRATA_ROUTE_RESIDENT_MTP` on the Coder | invalid memory read, context lost | Q215 | no (never set) |
| `--pcie-frac` as tuning | 41.0 → 34.7 t/s while the reported hit rate rose | Q181, Q192 | no |
| `--ple-io ram` | RSS 57 GB, killed; prompt −18 % at 4K where it fits | Q205, Q224, Q241 | no |
| `--mmap-experts` with enough RAM | prompt −13 %, first token +15 % | Q206 | no |
| `--lookup-chain 2` | 0.5 t/s | Q225 | no |
| `STRATA_CPU_IQ_ALL_EXACT1` | −11 to −60 % | Q232 | no |
| `parallel: 2` | slowed single requests on one rig; free on another | Q200, Q225 | keep 1 for single user |

### 5.3 Agent-harness levers (apply to both engines)

| Lever | Expected effect | Source | Status |
|---|---|---|---|
| Freeze the prompt prefix (system prompt, tool schemas, skills) | one break = full reprocess, ~313 s at 68K; follow-up turns 1.2–1.4 s | F13, F59; corpus §91–94 | adopt |
| OMP context window = server `-c` / `--max-context` | otherwise silent truncation, never compaction | F40 | adopt |
| llama.cpp `--cache-ram 12288 --ctx-checkpoints 8` | compaction 313 s → 14.7 s; 65K-token slot loss 300 s → 13.6 s | F37–F39, F42 | adopt on the llama.cpp server |
| `-np 1` with drafting | `draft-mtp` + `--parallel > 1` contaminates slots (#28286) | Q112, F69 | adopt |
| `STRATA_WATCHDOG_S` raised or 0 before 262K | the default 2 min kills long prefills (128K first token is 248 s) | Q233 | adopt |

### 5.4 llama.cpp fallback levers (production below ~70K)

| Lever | Expected effect | Source | Status |
|---|---|---|---|
| `-ub 2048` | prefill +8 % at 8K; OOM risk with the drafter at 68K | `bench:-ub sweep at 8K` | A/B at 68K |
| `--spec-draft-n-ubatch 256` | draft buffers ~1 GB → ~250 MB (frees room for ncmoe 4/5 or a cache) | `bench:Action 1` | A/B |
| MTP n-max 4–6, p-min | untested; n3 is only the best *tested* point | `bench:MTP n-max sweep` | A/B |
| Prefill-only ubatch (#23262), `-sm cost` (+3–4 %), `--moe-cache-cpu-share` | untried levers from our own log | corpus §83 | A/B |
| `-lm none -lzm off` | page faults stalled prefill to 2–3 t/s on 3× MI50 with this model | Q117; corpus §89 | correctness test |
| QSA gather path (`QWEN4EXP_QSA_GATHER=1`) | smoke test only (35.9 t/s at 8K, quality PASS) | `bench:Gather-QSA port` | A/B at depth owed |
| nickmatteo patch 0014 | fixes speculative-decoding state restore for qwen4exp | Q112; corpus §80 | later |
| Split-K decode attention | vLLM fork: decode at 61K 29.1 → 48.2 t/s from attention kernels alone | Q154, Q164 | later (needs a gfx906 implementation) |
| `GGML_CUDA_DISABLE_GRAPHS=1` | −0.6 % here | `bench` graph A/B; corpus §40 | no |
| DFlash on llama.cpp; drafter on the 3070 | −22.6 % | `bench:MTP n-max sweep`; F-row "Drafter on the 3070" | no |
| Keep the 3070 in the split (`-ts 42,6`) | +9.3 % decode / +11.3 % prefill vs the legal MI50-only config | `bench:MI50-only vs mixed split` | adopt |

### 5.5 Gated (approval or money)

| Lever | Expected effect | Source |
|---|---|---|
| Second MI50 32 GB (~$200–250) | every Q2_0 / IQ3_XXS expert in VRAM; `--pipeline-windows 2` +36–39 %; published 52–70 t/s at 262K on 2× MI50 32 GB with IQ3_XXS | Q174 (PR #5233), Q209, Q218; corpus §22 |
| +2×16 GB DDR4 (96 GB) | IQ3_S fully in RAM; clears the ~3.5 GB amdgpu SVM shortfall that blocks the 3070 prefill split | corpus §74; Q211 |
| Thermal pad / VRM airflow | lets >100 W sustain; ≈ +4 % decode, faster long prefill | `FINDINGS:Thermal-free ceiling`; Q239 |
| 3070 as a prefill card (PDHyperMix router) | prefill 2.4–4.3×, decode on the MI50 roughly unchanged (+1–8 %). The binding gate is the amdgpu SVM count, which charges the shared expert arena once per engine: Coder 23 GB × 2 fits; Q2_0 34 GB × 2 = 68 GB exceeds the ~64.5 GB limit (needs `STRATA_PIN_RESERVE_MIB` at a decode cost, or 96 GB RAM); IQ3_XXS does not fit. The 3070's 8 GB caps the prefill side near 64K with a fully resident KV. Third-party router, a launcher script and a `/dev/shm` remount are required. (Corrects "needs every expert on the decode card": PR #4819's single-MI50 decode arm was not fully resident.) | Q172, Q173, Q190, Q219, Q222; corpus §65, §70–75 |

---

## 6. Measurement protocol for every Strata arm (D5)

Each rule exists because a published or local run was invalidated without it.

1. **Serve mode only. Discard the cold pass; report the warm pass.** Cold deflation is 3–5× (Q237);
   a cold CLI run gave 2.88 t/s (Q225).
2. **Nonce-bearing prompts.** The prompt cache defeats naive re-runs (Q237).
3. **Pin `"sampling": {"presence_penalty": 0}`.**
   - Since 0.1.45 the card's 1.5 survives `temperature: 0`.
   - It costs ~25 % decode and disables MTP drafts (Q184, Q191).
4. **Determinism:** `--adapt-swaps 0 --pcie-frac 0 STRATA_IQ_MT_MIN=1`, compared with
   `STRATA_STATE_HASH` (Q222).
5. **Compare output text hashes, not just tok/s.** About 1 in 9 pipelined long runs changes text (Q244).
6. **Grep the startup log for:**
   - `resident RAM mode does not fit`: we are in the 4–5× penalty regime (Q201, Q228).
   - the slow direct-read warning: an SSD problem (Q241).
   - the `rocBLAS tuning enabled (… gfx906 …)` line: the prefill table is actually loaded (Q205).
7. **Watch storage reads during the first IQ3_XXS run.** An unpinned complement read 652 GB in one
   request (Q223).
8. **Wait ~10 s between stop and start.** The old engine's VRAM release races the new start (Q225).
9. **Record the engine string with each arm** (app and engine versions differ; Q212). Label the harness
   generation (Q226).
10. **Compare against llama.cpp at the same populated depth**, under the same 100 W cap and the
    `ab_compare.py` gates (GOAL measurement contract). Use several prompts: one prompt moved 31 % with
    identical flags (F64, F64b).

---

## 7. Run order (D4)

1. **Prebuilt image `xxdoman/strata-mi50:0.2.9`** (engine 0.1.55, digest `sha256:76542269…`) (Q195, Q249).
   - It carries the portable AVX2 CPU build, which avoids the Zen 1 SIGILL on the first token (Q223).
   - It also carries the wired gfx906 rocBLAS table, the F16 prompt path and the `dflash2.cpp` fix.
   - Container invocation: `--device=/dev/kfd --device=/dev/dri --group-add video --ipc=host
     --ulimit memlock=-1`, `HSA_OVERRIDE_GFX_VERSION=9.0.6` (Q174, Q218).
2. **Pack without `--compat-bf16`.** The completion marker is `native_experts.txt`. Reuse the n-gram
   shard via `--ple-gguf` (Q243).
3. **Arms**, each at 128K then 262K, populated:
   - **Coder IQ1_M** at full residency.
   - **IQ3_XXS** with `--resident-budget-gib`.
   - **Q2_0** as the fair control.
   - Flags: the §5.2 `adopt` rows.
4. **Baseline:** llama.cpp MTP n3 at matched populated depth.
5. **Switches**, one at a time: `STRATA_EXP_MODE=2` / `STRATA_MMVQ_WAVE=0`, then the six fork switches
   with recognition checked (Q245–Q248).
6. **`reasoning_effort` A/B** on our quality harness (Q200).
7. **Source build:** engine 0.1.58 with `-DSTRATA_PORTABLE=ON`, `-j8` and the `dflash2.cpp` call-site
   guard (Q223, Q235), then port single-card hunks from PR #5361.
8. **3070 prefill router**, only after the Coder arm works (Q222).

### Expected results (inference, not a forecast)

| Config | Expected decode at depth | Basis |
|---|---|---|
| IQ3_XXS | ~33–45 t/s | Q172, Q193, Q208, Q209 |
| Coder | ~40–50 t/s | between the 32 GB IQ2_XS row and the 48 GB Coder row: Q204, Q221 |
| llama.cpp at 262K | ~22–25 t/s | §2.1 |

No published row runs the Coder on exactly one 32 GB MI50 (Q204, Q226).

---

## 8. Corrections to existing documents

Applied on 2026-11-08 late to `FINDINGS.md` (~3 B → ~6 B active, 180 W cap, "UD broken", IQ3_XXS status), `NOTES.md`
(12–14 t/s at depth) and `AGENTS.md` (new traps). The handoff and corpus originals stay unedited (history).

| Location | Stale claim | Correct statement | Evidence |
|---|---|---|---|
| handoff §2; Q172, Q190, Q193 DERIVED lines | "llama.cpp 29.88 @68K decaying to ~12–14 at depth" | 14.02 t/s was a reading during the DPM0 clock pin at 150–180 W. At 100 W, llama.cpp held 23.5–24.0 t/s at 57K (no draft) and 27.3–30.1 t/s at 68K (MTP). Strata's advantage is therefore ~1.2–1.5×, not 2.4–2.8×. | `FINDINGS:Flash-Next optimization audit` (50,011-token run); `FINDINGS:Clock-pin stability`; `bench:MTP n-max 3 at 68K` |
| handoff §9 vs §13 | 47.5–49.1 t/s labelled as a single 16 GB MI50 (§9) and as 2× 16 GB (§13) | Single card (#3172's one-card arm) | Q209; corpus §2 |
| handoff §13 | "one 32 GB card has the same VRAM as two 16 GB cards → expect 45–59" | Two cards have twice the HBM bandwidth and compute; 45–59 is an upper bound | Q199 states the caveat itself |
| digest #9, corpus §42 | "IQ3_XXS / IQ3_S RAM-blocked" | Blocked only in full-RAM arena mode; fits with `--resident-budget-gib` | Q211, Q229, Q240 |
| digest levers table; corpus §41 | "Strata 0.2.1 −21 % on one card, parked" | Unfair comparison (§2.3) | this document §2.3 |
| FINDINGS §5, §8; rollup header | "~3 B active" | 6 B active (125 B main + 51 B n-gram table) | F31, F32 |
| FINDINGS §7 | "Power cap 180 W" | 100 W long sessions / 150 W ≤3 min bursts | GOAL H1; NOTES Safety |
| FINDINGS lever table, UD-Q2_K_XL row | "pack is now known broken" | Byte-verified complete; loss is capacity-confounded | F63, F63a |
| FINDINGS §5 | IQ3_XXS "Downloading" | Download nearly complete (2026-11-08 evening); verify hash and `gguf_meta` before use | handoff §23 |
| handoff §19 | "VBIOS ceiling unresolved; 100 W = 2–3× handicap" | `power1_cap_max` 225 W; power ~1 % on decode | NOTES Safety; Q64; Q244 |
| handoff §21 | "a Q8_0 n-gram table cannot coexist with 43 GB of experts in RAM" | The table is read from SSD under `--ple-io direct`; RAM is not the constraint. File availability is unverified | Q240, Q241 |
| handoff §22 | "`ttdxq` vLLM is the same lineage, not an option" | Lineage is shared, but the maintained fork claims qwen4exp / Q2_0 and was built here, never run | FINDINGS candidate engines; corpus Part 7 |
| handoff §2, §22 | "125B" vs "177B" | Both correct: 125 B main + 51 B n-gram table = 176.9 B | F32 |
