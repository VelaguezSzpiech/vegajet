# Sweep 14 — what actually beats Flash-Next on this rig (2026-11-08)

**Question asked:** any model better than `flash-next-unsloth` (UD-IQ2_XS/Q2_K_XL) or `flash-next-iq3xxs`
(ISTA IQ3_XXS) for general use and coding, that fits 1× MI50 32 GB + 1× RTX 3070 8 GB + Threadripper X399
+ 62 GiB DDR4-3000.
**Method:** 35 open-ended queries (Q261–Q295 in `results/research-log-mi50.md`), no model preconceptions
carried in; every candidate ranked on same-hardware evidence first, then quality evidence.
**Do not read this as a download list.** Nothing here is measured on our box yet except where it says so.

---

## 1. The two facts that reorder everything

1. **Our 26 t/s is an engine ceiling, not a model ceiling.** A 24 GB RTX 4090 runs a 45 GB build of
   *this same model* at **160–199 t/s** with 2,819–3,204 t/s prefill (Xolotl, 2026-11-02). Our MI50 has
   more VRAM than that card. Nothing about the model forbids 4–7× our number.
2. **Decode on our card tracks bytes read per token, and Flash-Next pays a tax no other candidate pays.**
   Flash-Next is 125 B transformer + **51 B lazy n-gram table** (28.8 GB ISTA / 95.37 GiB BF16 per ds4),
   with **6 B active**. Every alternative below either removes that table or doubles the active count.

---

## 2. Candidate matrix

Bytes are the *best fit for this box*; speed is someone else's rig unless marked **ours**.

| # | Model | Total / active | Best fit here | Speed evidence | Coding vs Flash-Next | Verdict |
|---|---|---|---|---|---|---|
| **1** | **Ornith-1.5-122B** (MIT) | 124.6 B / 10 B | UD dynamic **40.4 GB**; `16G64G` IQ3_XXS-B **51.7 GB**; Q2_K 53.4 | **42.6 t/s** on 16 GB GPU + 46 GB RAM, 953 t/s @8K, 0 % SSD waits; **31–34 t/s** on an RX 9070 XT + 64 GB desktop | **Leads on 7 of 9 shared rows**: SWE-bench Pro **76.9 vs 43.9**, NL2Repo 51.2/45.2, CyberGym 80/78, HLE-tools 48/38, BrowseComp 78.5/75.3, WideSearch 75.2/71.8, MCP-Atlas 74.6/74.1. Trails TB2.1 81.2/83.4, Toolathlon 70.8/71.4 | **PROMOTE — first experiment** |
| **2** | **DeepSeek-V4.1-Flash-1017** (MIT) | 552 B / 16 B | IST-DAS 2.00 bpw, ~258 GB on disk, 111 GB Engram on disk | **23.0 t/s decode / 170 t/s prefill on one MI50 32 GB + 62 GB RAM** (Strata + DSpark 0.65) — *not ours, same card and RAM* | DeepSWE 1.1 **77 vs 58.7**; AA v5 **33 = highest open-weight score** | **PROMOTE — highest ceiling, heaviest setup** |
| **3** | **Qwen3.8-27B** (Apache-2.0) | 27 B dense | Q8_0 29.7 GB — **100 % resident, no streaming** | **22.8 t/s on one MI50** (22.0 @16K, 20.4 @64K); MTP×3 → **51.8 t/s on short code**; max ctx 114,688 — *reported, same card* | SWE-bench Pro **65.5 vs 43.9**; loses TB2.1 71.9/83.4, NL2Repo 42.3/45.2 | **LEAD — cheapest quality jump** |
| **4** | **Laguna S 2.1** (Poolside) | 118 B / 8 B | IQ1_S 32.4 GB … Q4_K_M 89.4 GB ⇒ IQ2/IQ3 ≈45–60 GB | TB2.1 **70.2**; runs on 1×5090, 3×3090 and Strix Halo | Agentic-coding specialist; no shared-harness row vs Flash-Next | **LEAD — code-only bet** |
| **5** | **Qwen3.5-122B-A10B** | 122 B / 10 B | `16G64G` quant exists: **KL 0.035** (better than Ornith's 0.138) | **41 t/s** on the same 16 GB + 64 GB setup | Ornith's base model; safer generalist, weaker on the coding rows Ornith was trained for | **LEAD — fallback for #1** |
| **6** | Flash-Next **XQ 45 GB** (IndrasMirror) | same model | 45 GB, 2.61 bpw experts, 29 GB n-gram on disk | **199 t/s / 3,204 t/s** on a 4090 | Gauntlet 6.68 — best measured on this model, above Qwen's API | **Engine/quant lever, not a model swap** |
| 7 | Small fast tier | 26–35 B / 3–4 B | 17–20 GB resident | **Ornith-1.5-35B-A3B 108.9 t/s** (custom HIP engine) · Qwen3.5-35B-A3B ~52 · Gemma 4 26B-A4B 65–68 · Qwen3-Coder-30B-A3B 66.1 — all on MI50 32 GB | Clearly below Flash-Next on hard tasks | **LEAD — use for latency, not quality** |
| 8 | Muse Glimmer 30B (Meta) | 29.6 B dense VLM | **19.7 GB** + 1.63 GB DFlash + 1.4 GB mmproj | 128K ctx fits resident with room | AA v5 **6** — narrow agentic pitch | **LEAD — resident VLM only** |

### Dead, with the reason (do not re-open without new evidence)

| Model | Why dead here |
|---|---|
| **Ling-3.1-flash-1019** (v5 30) | 560–572 B, **573.8 GB FP8**, ~1.25 TB FP16 |
| **MiniMax-M3.1-Flash** (v5 29) | 428 B; smallest GGUF `AD-IQ2_XXS` = **112.2 GB, needs a 104.5 GiB machine** |
| **MiMo-V2.6-Flash** (v5 27) | 309 B / 15 B ⇒ ≈77 GB at 2 bpw — streaming only |
| **Inkling 2 Small** (v5 31) | 594 B **and weights unreleased** |
| **GLM-5.3-Flash** (v5 28) | 320 B / 328 GB; ds4 needs 128 GB even at Q2 |
| **Ling-3.0-tiny** | prefill *decreases* with context (2,293→1,218 t/s, 2K→12K) |
| **POCKET-26B** | no card, no benchmark, no community report in two queries |

---

## 3. Why #1 is the answer to the question as asked

Arithmetic on our own numbers, not a benchmark:

| | Flash-Next UD-IQ2_XS (now) | Ornith-1.5-122B @ IQ3_XXS-B (51.7 GB) |
|---|---|---|
| Pack bytes | 47 GB + 28.8 GB lazy n-gram | 51.7 GB, **no separate table** |
| Active params | 6 B | **10 B** |
| KV at 262 K ctx | grows with context | **6.4 GB total** (36 of 48 layers are constant-state DeltaNet) |
| Bytes/token @3.32 bpw | ~2.5 GB + n-gram gather | **~4.15 GB, one flat read** |
| Measured on comparable RAM | 26 t/s (ours, 1×MI50) | **42.6 t/s** (16 GB GPU + 46 GB RAM) |

Decode is bandwidth-per-token, so 4.15 GB/token against the MI50's 1024 GB/s is a **247 t/s** ceiling
[INFERENCE]; the 42.6 t/s figure was measured with a *weaker* GPU (16 GB) and a slower CPU, so our
32 GB + 16 threads should land above it, not below. Every expert that stays on the MI50 is bandwidth we
already paid for.

The quality claim is the author's own table (7 of 9 shared rows). One independent site (llamaperf) reports
the same model at 108.9 t/s for the 35B-A3B sibling on our card, which tells us the *engine path* is real;
it says nothing about the 122B's quality. **That is the experiment.**

---

## 4. Next experiments, in order, each falsifiable

1. **Ornith-1.5-122B, `zephel01` IQ3_XXS-B 51.7 GB, via our Strata/gfx906 path.** Question: does it decode
   ≥40 t/s on one MI50 + 62 GiB, and does it beat Flash-Next on a 20-task coding set we already run?
   Success = ≥1.5× decode **and** ≥ parity on tasks. Fails = quality regression OOD or pack won't load.
2. If the pack won't load: **'unsloth UD dynamic 40.4 GB' in plain llama.cpp** (`qwen3_5_moe` arch) with
   `--n-cpu-moe` tuned. This drops the Strata dependency entirely.
3. **Qwen3.8-27B Q8_0 fully resident** (29.7 GB) as the zero-risk option: measured 22.8 t/s already, and
   51.8 t/s on short code with MTP×3. This is the "two files, no engineering" answer.
4. Only if 1–3 all fail: **DeepSeek-V4.1-Flash-1017** (258 GB download, gfx906 patches) — highest ceiling,
   but a bigger project than the other three combined.

---

## 5. Corrections this sweep forces

- **"Pack must fit in host RAM" is a Strata constraint, not hardware.** ds4, Xolotl, Abyss and Delta all
  stream experts from NVMe. Recorded so the next session does not inherit the wrong limit.
- **AA Index numbers before 2026-11-02 are v4 scale and must never sit beside v5 numbers.** Flash-Next has
  *no* v5 index at all, so "is X better than Flash-Next" can only be answered on shared third-party
  benchmarks or on our own task set.
- **Flash-Next's SWE-bench Pro is 62.5 on its own card and 43.9 in Ornith's harness.** Both stand; the
  harness differs. Any lead size quoted must name the harness.
- **`flash-next-iq3xxs` is not a dead-end quant choice; it is a dead-end *capacity* choice** on 62 GiB —
  unchanged from the earlier finding, now with an alternative that fits.

## 6. On "encoding"

Read as *coding* for this sweep (every table above is coding/agentic). If the literal reading was meant —
text encoding, translation, structured output — the only specialist found is **PLaMo 3 Translate**
(Preferred Networks, 2026-11-05, open weights). One query; no size, speed or quality evidence yet. That
thread is `S14-5` in the queue and still open.

---

## 7. Second pass — after the arch gate (Q296–Q300)

### 7.1 The recommendation no longer needs a new engine

`~/src/llama.cpp` @ **80088fa (2026-11-06, b12171)** registers
`{ LLM_ARCH_QWEN35MOE, "qwen35moe" }` and ships `src/models/qwen35moe.cpp` with **40 ssm/DeltaNet
references and the complete `LLM_TENSOR_NEXTN_*` set** (`blk.%d.nextn.eh_proj`, `nextn.embed_tokens`,
`shared_head_*`, `LLM_KV_NEXTN_PREDICT_LAYERS`). Ornith-1.5-122B and its base Qwen3.5-122B-A10B are
`qwen35moe` — **they load in the build we already have, with MTP speculative decoding working.**

So the experiment is "download and set `-ngl 99 --n-cpu-moe N`", not "port an engine". The `16G64G`
IQ3_XXS-B file and the `tools/iq_pack.py` recipe were only ever needed for the **Abyss** engine.

### 7.2 Exact file sizes (HF API, not estimates)

| File | Size | Note |
|---|---|---|
| `UD-IQ1_M` | **40.4 GB** | smallest single file; heaviest quality cost |
| `UD-IQ2_XXS` | 42.0 GB | |
| `UD-Q2_K_XL` | 44.5 GB | |
| **`UD-IQ3_XXS`** | **49.5 GB** | **the pick** — one file, one quant step above what we run now |
| `UD-Q3_K_XL` | 59.8 GB (10.0 + 49.8) | too close to 62 GiB once experts are pinned |

**Against the incumbent: `UD-IQ3_XXS` 49.5 GB vs Flash-Next `UD-IQ2_XS` 47.0 GB + 28.8 GB n-gram** —
smaller total footprint, higher quant, 10 B active vs 6 B, and a near-flat 6.4 GB KV at 262 K.

### 7.3 How strong is the quality claim, really?

| Source type | What exists |
|---|---|
| Independent benchmark reproduction | **None.** sakutto, metallab, explainx and reviewramble all say every figure is Ornith's own, 5-run averaged, own harness |
| Vendor single-harness table | Beats Flash-Next on 7/9 rows; SWE-bench Pro 76.9 vs 43.9 |
| Behavioural write-ups | MindStudio (vision, single-file HTML, 80-language translation), goremy (Docker bug fix) |
| Real-rig speed, weaker box than ours | **r/LocalLLM 2026-11-04: 24 GB GPU + 32 GB RAM → 22 t/s on real coding** |

Two numbers bracket decode on consumer hardware: **22 t/s** (24 GB VRAM, 32 GB RAM, real coding) to
**42.6 t/s** (16 GB VRAM, 46 GB RAM, synthetic bench, NextN on 71 % acceptance). Our 32 GB + 62 GiB sits
above both on capacity, so >22 t/s is the floor to beat, not the target.

**Known negative signals, kept honestly:** the 35B-A3B sibling got "code quality subpar" from an
r/LocalLLaMA user; Ornith's 80-language translation output was reported wrong for low-resource languages
(Thai, Hawaiian, Zulu). Neither has been checked against the 122B, and the second is directly relevant to
the "encoding" reading of the question.

### 7.4 If "encoding" meant translation / text encoding

A different product answers it and it is cheap: **PLaMo 3 Translate (PFN, 2026-11-05), open weights,
0.8 B → 31 B**, built for offline edge translation with BF16/FP8/GGUF tiers and a `plamo-translate`
CLI/server. The 8B–31B sizes fit fully resident on the MI50 with no streaming at all.
Caveat from its predecessor: quantise **no lower than ~Q4** — IQ3_XXS/Q2_K_S/IQ3_S were withdrawn for
repetition and mistranslation. That is a different model class from everything else in this document: a
specialist that does one job, not a general assistant.
