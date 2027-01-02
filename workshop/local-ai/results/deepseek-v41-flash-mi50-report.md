# DeepSeek-V4.1-Flash-1017 on a single MI50 32 GB — operating report

**Status: NOT RUN ON THIS MACHINE.** Everything below is either a third-party measurement on hardware
equivalent to ours, arithmetic over published file sizes, or an explicit inference. Nothing here is a
result of ours. Date: 2026-11-08. Provenance for every number is in the right-hand column.

---

## 1. Why this model is the candidate

| Fact | Value | Source |
|---|---|---|
| Architecture | 552 B backbone MoE; **8 B active prefill / 16 B active decode**; causal encoder-decoder; native ViT vision | deepseek-ai/DeepSeek-V4.1-Flash card |
| AA Intelligence Index v5 | **33 — highest open-weight score on the board** | artificialanalysis.ai, 2026-11-07 |
| Agentic coding vs our model | **DeepSWE 1.1: 77 % vs Qwen3.8-Flash-Next's 58.7 %** (full-precision models) | aireleasetracker.com |
| Licence | MIT | model card |

The catch: it is 552 B. It cannot be held in 62 GiB + 40 GB VRAM. It runs by **streaming experts from a
RAM arena and then NVMe**, which is what every engine in this space now does.

---

## 2. The one measurement that matters most — someone already did our config

llamaperf community report, **AMD MI50 32 GB**, single card, engine **Strata**, IST-DAS 2.00 bpw set:

| Metric | Value |
|---|---|
| Decode | **23.0 t/s** |
| Prefill | **170 t/s @ 7.5 K prompt** (short ~30-token prompts: 30–40 t/s) |
| Host RAM | **62 GB** — ours is 62 GiB total |
| CPU threads | 24 (Threadripper-class) |
| Expert residency | **23.6 GB of 132 GB of experts on the card**; rest from a 46 GB RAM store, then SSD |
| Extras resident | 111 GB Engram table (separate file) + DSpark drafter |
| Disk | **~258 GB** |
| Context tested | up to 8 K, one request at a time |
| gfx906 support | **local patches, not upstream** |

Tuning ladder that produced it: **15.8** default → **16.7** at 24 threads → **19.6** with `--experts 5` →
**22.6–23.0** with DSpark at confidence 0.65. So a 45 % gain came from configuration, not hardware.

Reading: our box has *more* VRAM (32 GB vs the 23.6 GB they pinned) and the same RAM, so 23 t/s is a
floor for us, not a target — but only if the same knobs are set.

---

## 3. Quantisation — the exact sets and what each costs on disk

The ISTA-DASLab GSQ-RCO repo is **three overlapping expert ladders plus one shared engram**, not one pack.
All figures from the HF API on 2026-11-08; the whole repo is 525 GB, so "download the repo" is 2× the real need.

| Set | Experts only | bpw | + Engram 110.6 GB + DSpark 8.04 GiB | Fits our disks? |
|---|---|---|---|---|
| `IQ1_M` | **120.7 GB** (5 files) | 1.75 | **239.3 GB** | **YES today** — experts+drafter on `/` (128.7 ≤ 138), Engram on `$MNT/d` (110.6 ≤ 117) |
| `IQ2_XXS` | **138.2 GB** (5 files) | **2.00** | **256.8 GB** | ~2–10 GB short — this is the set the 23 t/s run used |
| `IQ2_XS` | 155.2 GB (5 files) | 2.25 | 273.8 GB | no |
| `Engram-IQ4_NL` | — | — | **110.6 GB, one file** | shared by all three; **43 % of the footprint**, read lazily but must exist |

**The engram is the trap.** It is a single 110.6 GB file, cannot be shrunk without touching quality, and it
is why the whole thing needs two volumes rather than one.

Other published packs for comparison: ds4 `ds41f-q2` = IQ2_XXS-Q2_K imatrix **341 GiB** (engram folded in);
`ds41f-mxfp4` 467 GiB; Xolotl's tuned RTX-4090 build **152 GiB**.

---

## 4. What 2 bpw actually costs — the honest quality position

The 77 % DeepSWE figure is a **full-precision model** result. At this quant class the evidence is different:

| Measurement | Value | Hardware |
|---|---|---|
| Next-token agreement with full precision | **86.9 %** (V4 build) | Xolotl, RTX 4090 |
| KL divergence | **0.306** (V3 was 0.405) | same |
| Perplexity vs full model | within **0.4 %** | same |
| HumanEval | **162/164** | same |
| Gauntlet agentic coding (7 multi-turn tasks, hidden tests) | **6/7 = 6.50** vs DeepSeek API **5/7 = 6.41** | same |

So at ~2 bpw the quantised model is measurably close to full precision on coding, and beat the vendor API
once on the author's own agentic suite. One run each — noise is real at 6 vs 5.

---

## 5. Engine options and the gfx906 problem

| Engine | Vendor-neutral? | gfx906 status | Notes |
|---|---|---|---|
| **Strata** (`~/src/strata-0.2.12`, mixa3607 ROCm 6.4.4 image) | AMD fine | **works — via local patches** | what the 23 t/s report used; already our engine of choice |
| **ds4** (dwarfstar.sh) | yes, ROCm added Oct 2026 | listed for **Strix Halo**, not gfx906 | easiest SSD streaming, `DS4_CUDA_ENABLE_SSD_PREFETCH` is CUDA-side |
| **Xolotl** (Strata fork, +71 k lines) | CUDA-first | no | best-tuned quants and the only measured 4090 numbers |
| **DeepInfer** (deepseek-ai official) | ROCm PRs closed | **MI350X/MI355X only** | not a path for us |

Constraint that survives all of this: **Strata cannot mix vendors**, so the 3070 cannot help this model
unless a second engine plus a router is built. Neither can it exceed the pack resident in RAM — but 239–257 GB
is on disk, not in RAM, so the streaming path is mandatory regardless.

---

## 6. Concrete run plan for this box

1. **Free ~10 GB on `/`** if you want the measured `IQ2_XXS` 2.00 bpw set (needed to reproduce 23 t/s).
   If not, `IQ1_M` 1.75 bpw fits today with ~9 GB spare and will decode slightly faster (fewer bytes/token)
   at some quality cost.
2. **Split the download**: Engram `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (110.6 GB) → `$MNT/d`;
   expert shards + `DSpark` (8.04 GiB) → `/`.
3. **Rebuild/confirm the gfx906 Strata** with the patches the report references — upstream has no gfx906
   support for this arch. Verify with a short 512-token decode before committing hours.
4. **Set the knobs that mattered**: `--experts 5`-class expert cap, 24 (or more) CPU threads,
   `STRATA_PIN_RESERVE_MIB` sized so the arena does not trip the SVM doubling, DSpark drafter at 0.65.
5. **Acceptance**: ≥20 t/s decode and ≥150 t/s prefill at 7.5 K, plus one real coding task finished.
   Below that, the answer is "our 26 t/s Flash-Next + a smarter model elsewhere", not "keep tuning".

## 7. Risks, stated plainly

- **This is an unofficial 2-bit build of a 552 B model.** Correctness on long agentic loops is unverified at
  this quant; the only evidence is 6/7 and 86.9 % agreement on one author's suite.
- **Disk is the binding constraint, not silicon.** 110.6 GB of engram is fixed overhead before a single
  expert byte.
- **gfx906 patches are ours to maintain.** Every upstream update can break them; the report itself says so.
- **Prefill on our path is the weak axis at short prompts** (30–40 t/s on ~30 tokens), which hurts agent
  turn-around more than decode does.

---

*Companion docs: `results/sweep14-model-landscape.md` (candidate ranking), `results/research-log-mi50.md`
Q261–Q301 (every query), `results/research-queue-sweep14.json` (open threads).*
