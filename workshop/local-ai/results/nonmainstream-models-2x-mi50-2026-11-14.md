# Non-mainstream open-weight models for 2× MI50 — 50–70 t/s without a multi-day optimization project

Date: 2026-11-14. Box: 2× AMD Instinct MI50 32 GB (gfx906, Vega 20, 1 TB/s HBM2 each, PCIe 3.0 x16, no
xGMI), 12-core Zen1 1920X, 62 GiB DDR4, idle RTX 3070. Engine assumed: stock llama.cpp with the HIP gfx906
backend (local `~/src/llama-build`, 174 architectures; or `xxdoman/llama-mi50-rocm7.2:v5` = b12128, 171
archs, flash-attention on gfx906). No Strata patches, no custom kernels, no per-model tuning.

**Verdict up front.** 50–70 t/s is not a hardware problem on this box; it is a *model-shape* problem. On one
MI50, a 3 B-active MoE at Q4 already runs **63–86 t/s** (measured, three independent reports + one run on
this box). Dense 27–30 B runs **~15–23 t/s** and only reaches 50+ with a drafter. So the shortlist is:
3–4 B-active MoEs at Q4 (fast tier) and dense-30B-with-DFlash (smart tier). The best non-mainstream picks
are **Muse-Glimmer-30B + DFlash** (agentic quality), **Kolibri-1 78B-A3.5B** (most quality that still fits
both cards), **Nemotron 3.5 Lightning 30B-A3B** (1 M ctx, cheapest), **Laguna XS 2.1 33B-A3B** (coding),
**GLM-4.7-Flash 30B-A3B** (cheap generalist), and **Nemotron 3.5 Bolt 74B-A9B** (2-bit 22 GB, 9 B active).

---

## 1. What the silicon actually delivers (measured, not modelled)

Anchors on this exact card class, all llama.cpp-class engines, single stream, no speculation:

| Setup | Model | Size | Decode | Source |
|---|---|---:|---:|---|
| 1× MI50, llama.cpp-gfx906, Q8_0 KV | Qwen3-30B-A3B-Thinking-2507 Q4_0 | 17 GB | **63.0 t/s** (79.9 t/s with FP16 KV) | llamaperf report |
| 1× MI50, llama.cpp ROCm | Qwen3-Coder-30B-A3B Q4_K_M | 17.3 GB | **66.1 t/s** (Q8_0 64.2) | llamaperf report |
| 1× MI50, Vulkan, `-ngl 99` | Ornith-1.5-35B-A3B IQ4_XS | 19.4 GB | **86 t/s** tg128, 1290 t/s pp512 | **this box**, `results/benchmarks.md` |
| 1× MI50, Ollama + MTP | Gemma 4 26B-A4B Q4_K_M | ~17 GB | 65–68 t/s | llamaperf report |
| 1× MI50, MI50-llama.cpp fork | Qwen3.8-27B Q8_0 (dense) | 29.7 GB | **22.8 t/s** (MTP×3 → 51.8 short code) | llamaperf report |
| 2× MI50, 145 W caps | Qwen3.8-27B Q6_K (dense) | 22 GB | 20.2 t/s | llamaperf report |
| 4× MI50, ROCm 6.4.3 | Qwen3.5-35B-A3B Q8_0 | 34.4 GB | 35.5 t/s | diegostrebel |
| 4× MI50 | Qwen3-Coder-Next 80B-A3B Q4 | 46 GB | 28.6 t/s | diegostrebel |
| 4× MI50 | Apertus-70B Q4 (dense) | 41 GB | 11.3 t/s | diegostrebel |
| 4× MI50 | gpt-oss-20b F16 | 12.8 GB | 86.7 t/s | diegostrebel |

Two regimes fall out of that table:

- **Dense models are bandwidth-bound, but the achieved bandwidth depends on the kernel, not the card** (all
  figures below are *local* measurements with run ids, not independently reproduced).
  Measured ladder on this silicon: pure contiguous read **849.5 GB/s** (83 % of 1 024), fused expert
  streaming **743.6 GB/s**, best end-to-end dense decode (tuned `MI50-llama.cpp` fork) **677 GB/s**, stock
  llama.cpp q8_0 matvec **409.9 GB/s** (`results/runs/20261109T1402Z-d476e7-t4-bwm3`,
  `…T1406Z-d476e7-t1-fmt-canonical`; the 4× MI50 Qwen3.5-27B Q8_0 at 14.63 t/s = 389 GB/s confirms the stock
  figure). So decode ≈ 680 / model_GB t/s with a tuned gfx906 fork, ≈ 400 / model_GB with stock llama.cpp:
  17 GB → 40 / 24, 22 GB → 31 / 18, 30 GB → 23 / 13, 41 GB → 16 / 10. A drafter (MTP/DFlash) multiplies
  this by 1.5–2.5×, and on this card a dense 27–30 B needs one to reach 50+ — but that is a statement about *this*
  card's dense bandwidth, not a law: a smaller dense model (≤12 B) clears 50 without any drafter, and an external
  base-matched drafter (EAGLE3/DFlash from another org) works too when one exists.
- **Small-active MoEs are kernel-bound, not bandwidth-bound.** A 3 B-active model reads ~1.7 GB/token —
  trivial for 1 TB/s — yet tops out at 60–90 t/s in llama.cpp (112 GB/s effective). The ceiling is wave64
  kernel/launch overhead on gfx906, not memory. Consequence: **more cards do not make a 3 B-active MoE
  faster**; the second card buys *capacity* (models 30–55 GB), not speed.

Practical rule for the 50–70 t/s target, no tuning:

- active ≤ 4 B and total ≤ 25 GB → 55–85 t/s on **one** card;
- active 5–9 B and total 45–55 GB → 40–60 t/s across **both** cards;
- active 10–16 B and total 55–62 GB → 25–40 t/s;
- dense 27–30 B → 15–23 t/s, or 40–75 t/s **with** a shipped drafter.

---

## 2. Tier A — 50–85 t/s today, one card, Q4, 3–4 B active

| Model | Total / active | Best fit | Quality evidence | Support |
|---|---|---|---|---|
| **Recursive Flint** (Recursive SI) | 39.8 B / **2.5 B** | UD-Q4_K_XL **25.05 GB**, UD-Q3_K_XL 18.5 GB | **TB2.1 54.9, SWE-bench Pro 89.7, SWE-V 74.2, LCB v6 80.3**, IFBench 89.2; Apache 2.0; 256 K ctx | `flint` arch **present in our build**; unsloth ships GGUFs (upstream needs their `iq1-narrow` branch for IQ1) |
| **Nemotron 3.5 Lightning 30B-A3B** (NVIDIA) | 30 B / 3 B | `AD-IQ4_NL` **19.7 GB** (Q4_K_M 25 GB) | MMLU-Pro 81.9, GPQA 75.4, SWE-V 51.6; 1 M ctx; KV ~6 KB/token, Mamba2 state 50 MB | `nemotron_h_moe`, b10326+; **in our build** |
| **GLM-4.7-Flash 30B-A3B** (Zhipu) | 30 B / 3 B | Q4_K_M **~17 GB** | SWE-bench 59.2, AIME25 91.6, GPQA 75.2; 200 K MLA; MIT | `glm4_moe`; upstream-merged |
| **Laguna XS 2.1 33B-A3B** (Poolside) | 33 B / 3 B | Q4_K_M **20.3 GB** + DFlash | SWE-V **70.9**, TB2.0 37.5; 256 K; OpenMDW-1.1 | `laguna`; DGX Spark: 90.4 → **122.7** t/s with DFlash |
| **Ornith-1.5-35B-A3B** (Ornith AI) | 35 B / 3 B | IQ4_XS **19.4 GB** | BenchLM 33 (weak estimate); below Qwen3.5-35B-A3B | `qwen35moe`; **86 t/s measured here** |
| **Mellum 2 12B-A2.5B** (JetBrains) | 12 B / 2.5 B | Q4 ~7 GB | LCB v6 **69.9** with 2.5 B active; code-only; Apache 2.0 | `mellum`; 6 checkpoints published |
| **North-Mini-Code-1.0 30B-A3B** (Cohere) | 30 B / 3 B | Q4 ~17 GB | benchmark table published as image only | `cohere2moe` (verify) |
| *reference:* Qwen3.5-35B-A3B / Qwen3-30B-A3B | 35/30 B / 3 B | Q4 17–20 GB | mainstream, but the measured 63–86 t/s baseline | `qwen35moe` / `qwen3moe` |

Notes that change decisions:

- **Nemotron 3.5 Lightning has no *good* 2- or 3-bit quant, and the published ones are not what they claim.**
  Its expert rows (1856, 2688) are not multiples of 256, so a requested `IQ2_XXS`/`Q3_K_M`/`Q2_K` falls back to a
  block-32 type and lands at 4.5 bpw / 18–19 GB — which is why public "Q2_K 18.91 GB" and "IQ2_M 18.85 GB" files
  exist at that size. The only true sub-4.5 bpw type that survives these shapes is `Q2_0`, and the packer measures
  it at **KLD 1.097, top-1 53 %** (unusable). So: budget ~20 GB, and treat any 19 GB file as a 4.5 bpw file.
  Settling check: read the tensor-type metadata of the exact artifact, not its name.
- **Do not assume MTP/DFlash helps this one.** On a 5090, MTP *costs* 30 % and DFlash 50 % because rollback
  restores 47.6 MiB of SSM state per step. On a memory-starved MI50 it may flip — measure, don't assume.
- **Laguna XS 2.1 is the coding pick**: SWE-V 70.9 at 3 B active, and its DFlash drafter is a shipped
  artifact (1.6 GB class), not a project.
- **Mellum 2** is the latency pick: 2.5 B active at ~7 GB should clear 100 t/s; quality is code-only.

## 3. Tier B — dense 30 B + drafter: 50–75 t/s with the best agentic scores that fit

| Model | Shape | Best fit | Quality | Drafter |
|---|---|---|---|---|
| **Muse-Glimmer-30B** (Meta MSL) | dense 29.6 B, 52 L, GQA 32/2, SWA 2048 on 3 of 4 layers, 131 K | official GGUF **16.8 GB** (+1.4 GB vision, +1.6 GB drafter) | SWE-V **76.0**, SWE-Pro 51.2, MCP-Atlas 75.5, TB2.1 51.7, OSWorld 65.9, GPQA 83.5 | **DFlash 16-token block drafter**, official |
| *reference:* Qwen3.8-27B | dense 27 B hybrid DeltaNet | Q8_0 29.7 GB | GPQA 89.2, LCB 90.3, TB2.1 73.0 | MTP×3 → 51.8 t/s short code on one MI50 |

Why this is the strongest single recommendation: the model is 17 GB, so a single MI50 reads it at ~40 t/s
dense; the W7900 (864 GB/s, same llama.cpp HIP path) measures **33.2 → 61.5 t/s** with DFlash at 0.24 draft
acceptance. Scaled to the MI50's 1 TB/s and its measured 66 % efficiency, the expectation is **40–45 t/s
baseline, 60–80 t/s with DFlash** — i.e. the target, on one card, with an official drafter and Apache 2.0
weights. Support merged upstream in b10353 (`muse-glimmer`), which our build already has.

## 4. Tier C — both cards, 45–55 GB, 5–9 B active: 40–60 t/s and a real quality jump

| Model | Total / active | Best fit | Quality | Support |
|---|---|---|---|---|
| **Kolibri-1** (Aleph Alpha) | 78 B / **3.46 B** | Q4_K_M **47.5 GB** (Q3_K_M ~37 GB) | GPQA 84.8, LCB 85.1, AIME 96.7, MMLU-Pro 80.1, SWE 69.2 (vendor); Apache 2.0; German+English | `kolibri1`, upstream since b11709; **in our build** |
| **Laguna S 2.1** (Poolside) | 118 B / 8 B | Q3_K_M **53.9 GB** | TB2.1 **70.2**, 1 M ctx; OpenMDW-1.1 | `laguna` arch exists; **S-level GGUF and drafter not verified** (XS is the launch-day llama.cpp model) |
| **Nemotron 3.5 Bolt 74B-A9B** (NVIDIA) | 74 B / 9 B | official 2-bit **22 GB**, or Q4_K_M 46.1 GB / Q5_K_M 52.7 GB | GPQA 88.8, TB2.1 53.9, BrowseComp 70.0 | `nemotron_h_moe`; own GGUF + drafter |
| **Kimi-Linear-48B-A3B** (Moonshot) | 48 B / 3 B | Q8 ~30 GB / Q4 ~15 GB | 2025-level; 1 M ctx via 3:1 KDA/MLA; MIT | `kimi-linear` |
| **Ling-3.0-flash** (Ant) | 124 B / 5.1 B | Q4 **~62 GB** | 512 experts top-8, KDA hybrid, 256 K, DSpark drafter, MIT | **no `ling` arch in our build** — verify before planning |

Kolibri-1 is the interesting one: 3.46 B active means it lands in the *fast* regime, while its weights need both
cards. Do the arithmetic in GiB, because the cards are 2 × 32 GiB = **68.7 GB**: Q4_K_M 47.5 GB (44.2 GiB) plus the
6.4 GB KV at 262 K (≈6.0 GiB) = **~50 GiB of 64 GiB, leaving ~14 GiB of headroom** for compute buffers. It fits, but
that is an arithmetic fit, not a load test, and 45–70 t/s is a hypothesis from active-parameter count — nobody has
measured this model on gfx906.
Caveats: German/English focus, thinking-heavy (drop `reasoning_effort` to low), and HN readers put it at
"about Qwen3.6-35B-A3B" quality, not at its card's headline numbers.

## 5. Tier D — smartest that fits, 25–40 t/s (below the target, listed for completeness)

| Model | Shape | Fit | Quality |
|---|---|---|---|
| **Nemotron 3.5 Super-VL 120B-A12B** | 120 B / 12 B | Q3_K_M 54.3 GB | GPQA 89.5, LCB 88.2, SWE-V 71.1, TB2.1 60.7 |
| **Step-3.5-Flash 196B-A11B** | 196 B / 11 B | IQ2 ~55 GB | SWE-V 74.4, MTP-3 built in, 262 K |
| **MiniMax M2.7 230B-A10B** | 230 B / 10 B | IQ1_M 60.7 GB | 1-bit weights; quality risk |
| **GLM-4.5-Air 106B-A12B** | 106 B / 12 B | Q3_K_M 49.7 GB | MATH-500 98.1, MMLU-Pro 81.4; superseded |

## 6. Rejected, with the reason (do not re-open without new evidence)

| Model | Why not here |
|---|---|
| **Raon-1-mini 28.8B-A4.3B** (Krafton) | Strong fast-class scores (GPQA 84.3, SWE-V 70.8, LCB 81.6). llama.cpp support **has landed upstream** (PR #31107) and a GGUF exists, but **our local build has no `raon` arch string**, so it cannot load until we rebuild. Not a dead end — a rebuild gap. |
| **ZAYA1-8B**, **Sarvam 30B/105B**, **Solar Open 2**, **GigaChat 3.5** | No architecture in our build (no `zaya`/`sarvam`/`solar`/`gigachat`); Solar/GigaChat are 250–432 B anyway. |
| **dots3-note** | 280 B total / 14–16 B active → Q2 alone ≈ 70 GB+, and 16 B active is 25–30 t/s territory. |
| **MiniMax-M3.1-Flash 428B**, **Hy3 295B**, **Hy4**, **MiMo-V2.6 309B**, **GLM-5.3-Flash 320B**, **Motif-3 314B**, **Inkling-Small 276B** | Smallest usable GGUF ≈ 77–112 GB at 1.5–2 bpw; needs a 104 GB+ machine. |
| **Ling-3.1-flash / Ling-3.0-flash 560–572 B** | 573 GB FP8. |
| **Kimi K3 / K3.1** | 2.8 T total / 104 B active. |
| **Ternary-Bonsai-2-27B** | 21 t/s measured at 64 GB; needs the PrismML fork; ternary buys size, not speed. |
| **Bonsai-8B (1-bit)**, **LFM2.5-24B-A2B** | 1.15 GB / 2.3 B active are fast but score 25.9–34.4 — below the models above at the same speed. |
| **DiffusionGemma 26B-A4B** | 15–20 tokens per forward is tempting, but −5 MMLU-Pro / −19 AIME vs the AR twin, and the diffusion loop is unproven on gfx906. |
| **Apertus-70B**, **Llama-3.3-70B**, **Qwen2.5-72B** | Dense 70 B: 11–12 t/s measured on MI50s. |
| **Nemotron 3 Nano 30B-A3B**, **EXAONE 4.0**, **Granite 4.x**, **Jamba 1.6 Mini** | Superseded by 3.5 Lightning / weaker per byte. |
| **gpt-oss-20b / 120b** | Mainstream, and 78–87 t/s — but 2025-level quality against the 2026 field. |

## 7. Next experiments, ordered, each falsifiable

All run with the existing gfx906 llama.cpp, `-ngl 99 -fa on --jinja`, KV `q8_0`, one slot, no source edits.
Record every run in `results/benchmarks.md` with the run id, per AGENTS.md.

1. **Muse-Glimmer-30B, 17 GB + DFlash, one MI50.** Question: ≥50 t/s decode and ≥ SWE parity with the
   current Flash-Next setup? Success = ≥50 t/s with the drafter, greedy-identical outputs on a fixed prompt
   set, and no regression on the 20-task coding set. Fails = DFlash acceptance collapses on gfx906.
2. **Kolibri-1 Q4_K_M 47.5 GB, layer-split across both cards.** Question: does a 3.46 B-active 78 B decode at
   ≥45 t/s when fully resident? Success = 45–70 t/s at 8 K ctx with 47.5 GB resident. Fails = 2-card split
   overhead or VRAM shortfall (then Q3_K_M ~37 GB).
3. **Nemotron 3.5 Lightning `AD-IQ4_NL` 19.7 GB, one card, MTP on vs off.** Question: does the 47.6 MiB
   SSM rollback matter at MI50 speeds, or does MTP help here? Success = ≥60 t/s either way and 1 M ctx usable.
4. **Laguna XS 2.1 Q4_K_M 20.3 GB + DFlash, one card.** Coding-agent A/B against Muse Glimmer.
5. **GLM-4.7-Flash Q4_K_M 17 GB.** Cheap control: if this hits 70+ t/s, the fast tier is confirmed and the
   remaining question is purely quality.

## 8. Uncertainties that must not be papered over

- **Two-card scaling is unmeasured for decode on this box.** The only 2× MI50 dense datapoint (Qwen3.8-27B
  Q6_K, 20.2 t/s at 145 W caps) is *slower* than the 1× MI50 Q8_0 number (22.8 t/s) — confounded by power
  caps and quant, but it is not evidence of 2× scaling. Treat both cards as capacity until a clean A/B exists.
- **Power caps matter for dense decode.** Current 100 W caps (FINDINGS) vs the 180 W used for the 86 t/s
  Ornith run and 225 W available. MoE decode is launch-bound and barely cares; dense decode does.
- **Quality numbers in tiers A–C are vendor self-reports** unless marked otherwise. BenchLM's independent
  lane disagrees with several cards (e.g. Nemotron 3.5 Lightning 23.1, Ornith-1.5-35B-A3B 33.0), so treat
  a 10-point spread as noise and gate on our own task set.
- **Architecture support is checked against the arch-name table of the built `libllama.so.0`** (source tree:
  174 names), not against a load test. Verified present in the binary: `muse-glimmer`, `kolibri1`, `laguna`,
  `nemotron_h_moe`, `mellum`, `glm4moe`, `kimi-linear`, `step35`, `minimax-m2`, `qwen35moe`. That proves the
  architecture is registered; it does not prove each GGUF's tensor layout loads. A 20-minute load test
  settles it per model.

## 9. Hardware measurements taken 2026-11-14 (e95503)

Read-only, while another session held the GPUs. Full detail appended to `FINDINGS.md`; this section records only
what changes a decision in this report.

| Measurement | Result | Consequence here |
|---|---|---|
| Host RAM triad | 46.2 GB/s (24 thr), 46.9 (12 thr), 48.7 (1 thr) | RAM is at a JEDEC fallback, not 3000. Irrelevant to GPU-resident decode; matters only for CPU-expert offload and the DSV41 Engram store |
| DIMM population | A 16 GB DR + B 16 GB DR + C 8+8 GB SR + D 8+8 GB SR; SMBIOS speed **Unknown** | Two mixed kits + 6 DIMMs on X399 = no shared XMP profile. "DDR4-3000" is a kit rating, not the running speed |
| Blower owner | `vifted.service` (CoolerControl inactive), pwm4 live 74–165 | Never call the fan unmanaged; no fixed duty is a stable fact |
| Links / IOMMU | both x16; IOMMU on, 9 groups | `iommu=pt` is the only untried platform knob (1–3 %) |
| Memory clock | no OD interface, **but** `staging/mclk/` stages pp_table variants 1050/1100/1150/1180 MHz; 1100 was applied on 2026-11-13 and reverted after a junction-90 trip, with no throughput result recorded | "Overclocking is impossible" was too strong. It is unsupported, staged, tried once without a result, and risky on a card that logs corrected errors |

**Correction to §1 of this report:** the 677 GB/s dense-decode figure is a *tuned* `MI50-llama.cpp` fork, not stock
llama.cpp (409.9 GB/s matvec; an independent 4× MI50 run measured 14.63 t/s on a 27B Q8_0 = 389 GB/s). Use
`t/s ≈ 680 / model_GB` only for a tuned gfx906 build, and `≈ 400 / model_GB` for stock.

---

## Addendum 2026-11-16 (01a1e483) — Hy4 flash: no weights yet, and the size arithmetic

Asked whether quantised Hy4 flash fits this box. Short answer: **nothing to test yet** — Hy4 flash
was released on 2026-11-16 as an API model only. Weights are "planned", with no date.

**Availability check (2026-11-16).** HF model search `hy4` = 29 repos, newest 2026-11-13, all
`Hy4-preview`; direct probes for `tencent/Hy4-Flash`, `Tencent-Hunyuan/Hy4-Flash`,
`tencent-community/Hy4-Flash` and every plausible `*-GGUF` org return 401. ModelScope's `Hy4` search
returns 30 rows, all `Hy4-preview`. The GitHub org `Tencent-Hunyuan` carries `Hy4-preview` only.
Research log: Q1917.

**Released shape (Tencent, via two secondary reports).** 224 B total *including 64 B Engram*, 12 B
active, 1 M context, hybrid attention + LatentMoE + Engram, KV cache 1/24 of Hy3 and 1/6 of Hy4.
Tencent's own serving stack uses 4-bit weights, i.e. ~112 GB, on an 8-GPU node.

**Quant ladder, calibrated on the only real Hy4 file sizes we have** (770 B preview, AngelSlim GGUF):

| Quant | Preview 770 B | bits/weight | Scaled to 224 B |
|---|---:|---:|---:|
| Q4_K_M | 467.29 GB | 4.85 | **135.9 GB** |
| UD-IQ1_M | 235.35 GB | 2.45 | **68.5 GB** |
| STQ1_0 | 229.41 GB | 2.38 | **66.7 GB** |
| hypothetical IQ1_S-class | — | ~1.58 | ~44 GB |
| hypothetical sub-1.5 bpw | — | ~1.4 | ~39 GB |

Box capacity: 2 × 32 GiB MI50 = **68.7 GB VRAM** (≈60 GB usable for weights after KV, buffers and
context) plus **62.67 GiB DDR4**. So:

- **Q4 (136 GB): impossible.** It exceeds VRAM + RAM combined (137 GB) before any KV cache, and a
  CPU-offloaded 12-B-active MoE at that size would not be a usable agent engine.
- **2.4 bpw (67 GB): does not fit resident.** It is at the VRAM ceiling with zero room for KV or
  compute buffers, so ~8-12 GB of experts would have to live in RAM — the hybrid path measured here
  at 1.35 t/s (layer-split A/B, `batch/runs/20261115T2242Z`) is not a real option.
- **≤1.75 bpw (≤49 GB): would fit**, leaving 10-15 GB for KV and buffers at 8-32 K context. Nobody
  has produced such a quant for the preview (their floor is 2.38 bpw), and 1.5-1.75 bpw on a
  12-B-active model is a large quality bet.
- **Engram is the wildcard.** 64 B of the 224 B is Engram (n-gram/table memory), whose bits/weight
  need not follow the dense ladder. If the 64 B Engram table is stored at ~4 bits (≈32 GB) the
  backbone is 160 B and the whole file grows well past the 68 GB estimate; only a 1-bit Engram
  (~8 GB) keeps a 2.4 bpw total anywhere near 64 GiB.

**Engine support is a second gate, independent of size.** Hy4-preview needed an out-of-tree llama.cpp
patch (`hyv4` arch, `src/models/hyv4.cpp`, plus a custom STQ1_0 quant) — it is not in any local tree,
and flash adds LatentMoE + Engram + hybrid attention on top. On gfx906 that is a HIP port of a new
architecture, not a `-ngl` flag.

**Correction to §6 of this document.** The rejected table lists Hy4 under "smallest usable GGUF
≈ 77–112 GB at 1.5–2 bpw". The measured preview files contradict that: the floor is **229 GB**
(STQ1_0) at 2.38 bpw, and Q4_K_M is 467 GB. The row's sizes should not be used for planning; the
"does not fit" verdict stands and is in fact stronger.

**What to watch (and the one thing that would change the verdict):** a `Hy4-Flash` weight repo on HF
or ModelScope, then a `*-GGUF` quant ladder. The decision point is a ≤1.75 bpw total (≤49 GB) or an
Engram split that can live in host RAM. Anything at or above ~2.2 bpw is out of reach here.

### Addendum 2 (same day) — three-card scenario ("what if 98 GB VRAM")

Numeric answer only; no card is present. 3 × 32 GiB = **96.0 GiB = 103.0 GB**, of which ~84 GiB
(90 GB) is realistically available for weights after compute buffers and KV.

| Build | Size | 2 cards (68.7 GB) | 3 cards (103 GB) |
|---|---:|---|---|
| 2.4 bpw (preview's floor) | 67 GB / 62 GiB | no (zero slack) | **fits**, ~22 GiB left for KV |
| backbone-160B + 4-bit Engram | ~80 GB / 75 GiB | no | **fits**, ~9 GiB left |
| 3.0 bpw | 84 GB / 78 GiB | no | tight fit, ~6 GiB left |
| 3.5 bpw | 98 GB / 91 GiB | no | no |
| Q4_K_M | 136 GB / 127 GiB | no | no |

So a third card turns a borderline "2.4 bpw with experts in RAM" into a clean resident load at
2.4-3.0 bpw, and only Q4 stays out of reach. Two caveats, both inference rather than measurement:

- **Throughput does not follow capacity.** With layer split, the active experts of one token are read
  once regardless of card count and each layer is computed by one card at a time, so decode is set by
  a single card's achieved bandwidth. Tensor parallel is the only route to more bandwidth, and TP2 is
  proven here (reference reproduction 56.66 t/s, run 2026-11-16 23:50Z; qualified f16-KV serve 47.68
  t/s). TP3 over three cards with no P2P is untested and all-reduce grows.
- **Hardware gates before any purchase (S4 approval):** PSU headroom for 3 × 100-150 W GPUs, a free
  x16 slot (X399 AORUS PRO has 4; 2 MI50 + the 3070 occupy 3), physical clearance for a third 2-slot
  blower, and guard/fan coverage for a third device. None of these was checked.
