# MI50 findings digest — the best of 60 queries, ranked

One page. Every claim carries a number and a source. Detail lives in `results/community-mi50-corpus.md` (Parts 1–9); provenance in `results/research-log-mi50.md` (Q1–Q60).

**Our baseline:** llama.cpp b12171 `80088fa`, Q2_0, MI50 32 GB + RTX 3070, 100 W → **23.2–24.0 t/s at 60–71K**, 27.8–30 t/s short at 150 W, prefill 236–247 t/s, quality PASS.

> ⚠️ **Noise floor before believing any of this.** Two of our runs with byte-identical flags landed **27.8% apart** (23.13 vs 29.56 t/s) purely from DPM state and an attached profiler. Any A/B must match `loaded_clock_ranges`, pin DPM, and match peak power — or a 28% swing is free. `scripts/ab_compare.py A B` checks that and applies the 5% bar. Detail: `results/benchmarks.md` → "Measurement-noise floor".

> ⚠️ **Superseded 2026-11-08 late, single-card direction.** "Strata parked until card #2" (levers table, plan step 1)
> and "IQ3_S/IQ3_XXS RAM-blocked" (finding 9, plan step 2) are no longer current.
> - Strata **0.2.12**, source-built for gfx906, decodes **35.4–37.7 t/s at 4K–65K** on Q2_0 on one MI50 (measured,
>   `results/benchmarks.md`).
> - Partly resident quants fit with `--resident-budget-gib` (Q211, Q229).
> - Current plan: two user-selectable models, ISTA Coder IQ1_M (fully resident) and Unsloth UD-IQ2_XS v3.1. See
>   `FINDINGS.md` "Current direction" and `results/full-context-decisions.md` §8.

---

> ⚠️ **Provenance.** An independent cold audit (`results/independent-extraction-opus.md`) found that the sources behind findings **3, 5, 6, 7** and some lever rows come from an earlier 18-query pass, **not** from the 60 queries in `results/research-log-mi50.md`. Where a number has no traceable source it is marked `[unsourced]` below. Findings 6 and 8 have since been **measured on this box** and are corrected accordingly.

---

## The ten findings that change what we should do

### 1. Our card does 48 t/s, not 23 — **single source, and the outlier**
[fettliu/Strata-MI50](https://github.com/fettliu/Strata-MI50): single MI50 **32 GB**, IQ3_XXS, 131,072 context, **110K prompt → 48 tok/s decode**, on a **31 GB RAM** host.

**Caveat from the audit:** this is the only source for 48 t/s. The other two logged single-32 GB-MI50 runs are **36.0** and **36.8 t/s**. Treat 36–48 as the band and 48 as the best case, not the expectation.

### 2. Same machine, two engines: 21–27 vs 45–75 t/s
| Rig | llama.cpp | Other engine |
|---|---|---|
| 2× MI50 16 GB, IQ1_M, 128K | 26.9 t/s | **50.1 / 47.8 / 45.7** (Strata) |
| 2× MI50 16 GB, 17K agent prompt | 26.9 t/s | **57–59** (Strata) |
| 2× MI50 32 GB, 27B Q6_K | 18.4 (Vulkan) | **69.5** (Castagna) |
| MI50, IQ3_XXS | 21 | **60** (Strata) |

We sit exactly at the llama.cpp line. **The engine is the bottleneck.**

### 3. Decode tracks expert residency, almost linearly
| Residency | Slots | Hit rate | Decode |
|---|---|---|---|
| 100% (2×16 GB, 85 W/card) | 12,288 | 100% | **50.1 t/s** |
| ~100% (Radeon VII + Pro VII) | 12,265 | ~100% | **75.5 / 70.1** |
| 98–99.7% (2×16 GB, 0.2.1) | 12,245 | 98–99.7% | **74.5 t/s** |
| ~78% (1×32 GB, 150 W) | 19,304 | 97–99.5% | **36.0 t/s** |
| ~59% (1×16 GB Pro VII) | 7,245 | 87.7–89.6% | **24.2 t/s** |

Context is nearly free: 36.0 → 33.5 t/s from 4K to 128K. **Capacity, not context, sets the ceiling.**

**Caveat from the audit:** this table mixes **12,288- and 24,576-expert denominators**, and several rows report a *hit rate* rather than true residency. Read it as direction, not as a calibrated curve.

### 4. A second 32 GB card flips us to 100% residency — arithmetic, not luck
Q2_0 weights = 37.3 GB (33.97 experts + 3.37 dense). In 64 GB VRAM that leaves **~26 GB spare** for KV + MTP + buffers. Two cards ≈ **50–75 t/s** on the evidence above.

### 5. Prefill is a separate, larger wall — a **16 GB modded** 3070 solves it, not ours
[PDHyperMix-Strata-gfx906](https://github.com/MarcoTool/PDHyperMix-Strata-gfx906), on a **Threadripper 1920X / X399 / PCIe 3.0** — our exact platform:

| | 2× MI50 prefill | + 3070 (16 GB, unlocked) |
|---|---|---|
| 16K | ~400 t/s | **1,533 t/s** |
| 32K | ~400 | **1,597** |
| 128K | ~400 | **1,643** |
| 32K TTFT | ~80 s | **22.5 s** |

Decode stays on the MI50s at **40.5 t/s @128K**. Total time for a 32K prompt + 200-token answer: **85.2 s → 27.8 s**.

**Caveats from the audit — both material:**
- Their prefill card is a **16 GB modified board with FP16/BF16 unlocked**. It needs ~9.5 GiB and they recommend **12 GB**; **ours is 8 GB and does not fit this configuration.**
- They run **96 GB of RAM** and need ~72 GB (47 GiB shared expert arena). **We have 62 GiB.**
- Their `2× MI50` prefill baseline is the **~400 t/s** figure, not the 399/391/384 `[unsourced]` triple previously printed here.

### 6. `GGML_CUDA_DISABLE_GRAPHS=1` — **measured on our box: no effect (−0.6%)**
Castagna Veloce reported "HIP graphs off: **+4% plain decoding and +2% with MTP**" on MI50 with this model. We ran it:

| arm | decode t/s | prefill cold | peak power |
|---|---:|---:|---:|
| graphs on | **27.89** | 295.5 | 122 W |
| graphs off | **27.73** | 297.1 | 129 W |

**Δ −0.6%, inside the 5% bar. The claim does not reproduce. Closed.** (Our probe did show capture churn — 17 update-fallbacks — so the mechanism is live; it just does not cost what it did on their rig.)

### 7. gfx906's QSA top-k wastes the GPU at small query counts
[Strata PR #3987](https://github.com/Niko1221/Strata/pull/3987): one 256-thread CTA per query kept **1–6 of 60 CUs** busy and cost **12 ms of every decode window at 258K**. Two-stage split = **6× faster, bit-identical, +4% decode**.

| Context | default | split |
|---|---|---|
| 64K | 0.114 ms | **0.081 ms** |
| 131K | 0.210 | **0.086** |
| 258K | 0.324 | **0.118** |

Same defect class explains why **MTP loses at depth**: verify batches are small and re-run this path per token.

### 8. Token parallel is unavailable for our model — settled
`--split-mode tensor` fails on MoE/hybrid and state-space architectures (`LLAMA_SPLIT_MODE_TENSOR not implemented for architecture`). qwen4exp is GDN+QSA+MoE ⇒ **layer split is the only multi-GPU path in llama.cpp**, which is also the right choice on PCIe 3.0.

### 9. Quant: Q2_0 is the 2-card target; IQ3_S is blocked by RAM
| Quant | shard-1 | full pack | full-residency host RAM |
|---|---|---|---|
| **Q2_0** | 37.6 GB | 66.4 GB | ~37 GB → **fits** |
| IQ3_XXS | 47.0 | 75.8 | 47 GB → tight |
| IQ3_S | 54.8 | 83.6 | **~79 GB pack in RAM** → community: "only worked on a 121 GiB host" |

**Correction (2026-11-08, F63/F63a): a second quant of our model *is* on disk and already measured —
`UD-Q2_K_XL`, 74.11 GiB.** Byte-verified complete (`scripts/gguf_meta.py`: tensor bytes match each file
exactly; shard 1 is 10 MB because it holds metadata and zero tensors, which is legitimate). Its shard 4 is
**our own copy of the ISTA engram**, patched with the 1-based `set_split.py`, which is why its size equals
`Q2_0` shard 2 to the byte. It loads and decodes — 175.3 pp / 20.06 tg at ncmoe 24, 191.6 / 21.12 at
ncmoe 20, versus `Q2_0` 213.3 / 25.98 at ncmoe 10 — and **MTP works with it** via the standalone draft.
The gap is **capacity, not kernels**: +12.26 GiB forces a worse placement. Quality with the substituted
engram is unmeasured. So the table above is about *downloads*, not about what is available tonight.

### 10. Residency beats quant size once it fits
Single MI50 32 GB, Qwen3 Coder 30B-A3B fully resident: Q4_K_M (17.28 GiB) **73.10** t/s vs Q8_0 (30.25 GiB) **70.50** t/s. And decode decays with generated length at fixed context: 73 → 56 → 21 t/s at 128 → 2,048 → 16,384 tokens. **Any "t/s" without a length is meaningless.**

---

### Findings the second pass over all 60 queries added

| Finding | Number | Why it matters |
|---|---|---|
| Launch count *is* the serialization | A C-dispatch + kernel-P2P rewrite cut **192 → 64 launches/token** and took TP=4 from 15.3 → **53.74 t/s (3.51×)** on MI50 (dense model) | Only hard evidence that the launch chain, not bandwidth, is what a better dispatcher wins |
| Quant can 3× decode at equal residency | IQ3_XXS arena-resident **90 t/s** vs IQ3_S **30 t/s**, same engine/card | **RAM-BLOCKED here**: needs the ~75.8 GB pack in host RAM, we have 62 GiB. VRAM was never the constraint |
| Strata cannot mix vendors | Strata docs: "an engine drives one make of card" | Our `-dev ROCm0,CUDA0` split is a **llama.cpp-only** capability. A Strata move spends it; the 3070 prefill plan must be two engines + router |
| Prefill regression is worse than decode | Same IQ3_S file: **6,300 vs 700 t/s prefill** (9×) vs 97 vs 25 decode (3.9×) | Long agentic sessions are prefill-heavy, so this hurts more than the decode gap |
| ngram-mod is workload-conditional | RTX 3060: 18 t/s generic → **40 t/s on code edits, 2,794/2,816 drafts accepted (~99%)** | Our +3% ngram test used a non-edit prompt. We tested the wrong workload |
| Power headroom is hidden by our cap | MI50 MoE examples at **145 W: 67–104 t/s** | We run at **100 W by choice**; every number here is at that cap |
| Offloaded-expert PCIe cost | x16 card streams **15.01 GiB over PCIe for a 2.3K-token read** | The per-read penalty of `-ncmoe 4` |
| MTP VRAM is not the blocker | Drafter head is **889 MB** | Our blocker is missing MTP tensors in the GGUF, not space |
| Two hard warnings for the higher-quant plan | IQ3_S **fails to start** on a 64 GB-visible host (arena exhausts RAM, **error 1453**); **Tensile ABI is unstable — never mix builds**; `SOLVE_TRI` fails on linear-attention models | Directly constrains the IQ3_XXS/IQ3_S upgrade path |



## Levers with measured gains, ranked

| Lever | Gain | Cost | Status |
|---|---|---|---|
| **System RAM to 96 GB** (2 free slots; board takes 512 GB) | **Not a decode lever — hypothesis tested and rejected (F64b).** The arithmetic gap is real (61.86 GiB model vs 42 GiB cached) but measured device reads during a full 68 K arm were **0.0 MiB/s**: the hot expert set fits in cache, so more RAM costs nothing off decode. Buy it for robustness (larger context, second engine), not speed | ~2 DIMMs | **deprioritised — was promoted, then measured down** |
| **Base-matched DFlash** (`--spec-type draft-dflash`, n-max 3, block-size 16) | reference **+35 %** (55.9 → 75.2 t/s, 54 % accept) — but on **Gemma-4-26B-A4B UD-Q4_K_M, 16.95 GB, fully resident**. Mechanism transfers; magnitude does not | drafter on disk (350 MB), build supports it, flags known | queued by peer — treat as an experiment, not a forecast |
| **`-ub 4096`** (we run 1024) | **+46 % prefill**, +50 % short gen | 1 flag | untested here |
| **`--spec-draft-n-max 2`** + **Q4_0 draft head** | **+19 %** (6→2) and +? from smaller head on MoE | both files on disk | untested here |
| **`power1_cap` 100 → 225 W** | firmware already permits it, no flash, no OD table | thermal — our 150 W run gave +19 % | available, approval-gated |
| Strata 0.2.1 engine swap | **−21% on one card** (21.96 vs 27.80 t/s, measured here); community +90–200% **only at full residency** | build + 2 clang edits | **parked until card #2** |
| Second 32 GB card (residency) | 23 → 50–75 | hardware | arriving |
| 3070 as prefill card | prefill **+380%**, TTFT −73% | 2 engines + router | planned |
| `--pipeline-windows 2` (Strata) | **+36%** decode | 1 flag | untested |
| `--trim-stage-weights` | +5% prefill | 1 flag | untested |
| `STRATA_HIP_PROMPT_F16` + CPU prefill share + `--short-read 128` | **+27–29%** prefill | 3 env/flags | untested |
| `GGML_CUDA_DISABLE_GRAPHS=1` | **+4%** decode, +2% MTP | 1 env var | **running** |
| Whole KV in VRAM (`--kv-resident`) | +4–14% every length | costs expert slots | untested |
| gfx906 2-stage QSA top-k | 6× kernel, +4% @258K | 1 patch | untested |
| mi50grad TP=2 (dense only) | +59% (20.4→32.3) | custom engine, P2P | not applicable to MoE |
| ROCm version change | claimed +20–30%, **contested** | rebuild | low priority |
| ~~BIOS XMP / ReBAR~~ | ~~+24%~~ | — | **already captured**: triad 89.5 GB/s, 3070 BAR1 = 8 GB |

---

## Dead ends — closed with evidence

- **CUB/top-k CPU fallback**: gate is `ne[0] <= INT_MAX`, `top_k_radix_cuda` runs on GPU. Peer verified in source. Refuted.
- **Tensor parallel for qwen4exp**: not implemented for MoE/hybrid.
- **Infinity Fabric on MI50**: bridge adapters unobtainable. Vega II Duo MPX is the only cheap-ish IF path ($1,500–1,800/card, 64 GB each) but MPX power delivery in a normal PC is unverified and IF only pays for TP, which we cannot use. 4× MI50 = 128 GB for $800–1,600 and is the better buy.
- **"89% idle HBM"**, **thermal-only**, **cache-size-only**, **`-ncmoe 3`** (OOM at 64K), **ngram** (+3%), **Furnace** (−38% decode), **KV q8** (−3%), **`-nkvo`** (−65%), **output head on CPU** (−13%).
- **“No P2P on MI50”** — wrong. P2P works over BAR1 ([DByte308/x99-p2p-fix](https://github.com/DByte308/x99-p2p-fix)); mi50grad runs kernel P2P allreduce at **119 → 79 µs**.

---

## Our platform, audited

| Item | State |
|---|---|
| Board | Gigabyte **X399 AORUS PRO** — 2× PCIe 3.0 x16 + 2× x8 + 1× x4 (**the x4 is PCIe 2.0**, corrected from the audit) ⇒ 4 GPUs viable |
| CPU | Threadripper 1920X, 64 PCIe 3.0 lanes |
| RAM | 64 GB in 6/8 slots (mixed 2×16 dual-rank + 4×8 single-rank) ⇒ **2 slots free, +2×16 GB = 96 GB**; firmware reports **Maximum Capacity 512 GB across 8 devices** (`dmidecode -t 16`), so 96 GB is trivially supported. **triad 89.5 GB/s ⇒ ~2,933–3,200 MT/s — already tuned** |
| 3070 ReBAR | **already enabled** (BAR1 = 8 GB of 8 GB) |
| MI50 link | Gen4 endpoint behind Gen3 x16 root ⇒ **effective PCIe 3.0 x16 (~13.8 GB/s)** |
| VBIOS | `113-D1631711-100` (build 563528). A community claim says `113-D1631700-111` fixed a 16 GB-visibility symptom; not adopted (our card exposes 32 GB fine; flashing is approval-gated) |
| rocprofv3 | **broken** — SDK ring_buffer mmap errno 22 → exit 139, no output, twice, including normal exit |

---

## The plan, in order

1. **Now, no new hardware — llama.cpp, not Strata.** Measured today: single-card Strata 0.2.1 gives **21.96 t/s** decode vs llama.cpp **27.80** on the same card, with prefill a wash (296 vs 285). The engine swap is a residency win, so it is parked. **Biggest measured lever on the box: MTP `--spec-draft-n-max 3`.** **+54.2 % decode at 10K** (26.35 → 40.63 t/s, matched power 140 vs 139 W) and **+72.5…+83.0 % at 68K** (matched pair 16.51/16.50/16.47 → 28.47/29.88/30.14, prefill −4.5 %). **Adopt at every depth** — the earlier "off at ≥68K" rule came from a config mismatch and is retracted. Caveat: §"MTP hazard" below — `-np 1` only. `GGML_CUDA_DISABLE_GRAPHS` is **REJECTED as inconclusive** (arms differ by 7 W peak and 2–3 °C on every sensor), not closed as a null. The **3070 stays in the chain**: legal-config comparison gives mixed **27.89** decode / **295.5** prefill vs MI50-only **25.52** / **265.5** ⇒ **+9.3 % decode, +11.3 % prefill**.
2. **Card #2 arrives:** full residency is the whole game. Q2_0, Strata 0.2.1, `--trim-stage-weights`, `--pipeline-windows 2`, KV in VRAM. Target **50–75 t/s**. Note IQ3_XXS is unreachable on 62 GiB of RAM, so Q2_0 is the ceiling until RAM is upgraded.
3. **Add the 3070 as prefill:** 1,500+ t/s prefill, 32K TTFT ~22 s. Interactive latency stops being prefill-bound.
4. **Cards #3–4:** IQ3_S fully resident + 256K KV (needs a RAM upgrade too), or UD-Q4 tight. 80+ plausible.

**Bottleneck order shifts as hardware lands:** 1 card → expert capacity; 2 cards → QSA small-batch efficiency + host interconnect; 4 cards → host RAM and KV.

---

## MTP hazard — qwen4exp is not cleared for speculative decoding (2026-11-08)

Our `--spec-draft-n-max 3` result (+54.2 %) passed a single-slot, single-turn quality check. That is
**not** sufficient. Upstream issues, all open:

| Issue | What it says | Effect on us |
|---|---|---|
| **#28049** | Speculative decoding keeps accepted tokens **past EOG**; scope note: *"qwen35 is on `llm_arch_supports_rs_rollback()`, **qwen4exp is not**"* | Our arch is explicitly named as exposed |
| **#28019** | qwen4exp **multi-seq split replay corrupts recurrent state** under rs rollback — the reason the arch is excluded | Multi-slot unsafe |
| **#28425** | Recurrent/hybrid `seq_rm` partial rollback is unreachable outside speculative decoding | Server prompt-cache reuse affected for this arch |
| **#28286** | `draft-mtp` + `--parallel > 1` → **cross-slot content contamination** | **`-np 1` is mandatory** |

Candidate fix: `nickmatteo/Qwen38-FlashNext-Q3PLE-MTP` patch `0014` — "fix speculative decoding and add
native MTP" (conv-state write ignoring ring banks; PLE n-gram history unable to rewind losslessly;
rejection path never restoring state).

**Rule:** adopt MTP n3 with `-np 1`, and require a **same-session 3-turn prefix-reuse test** before
agentic use.

## Corrections adopted from the coverage audit

| Old claim | Corrected | Why it matters |
|---|---|---|
| `--kv-resident` +4–14 % | **−10 % on a single card**; the +4–14 % needed displaced experts to move to a *second* GPU | We are single-card — do not enable it expecting a gain |
| "Context is nearly free" | **Strata-only.** llama.cpp/CUDA drops 40–70 % by 114–131K across 4 sources | Our 23.2 t/s @68K is on the decaying curve; never compare it to Strata's flatness |
| Furnace = "−38 % decode" dead end | Measured on a quant **Furnace does not repack** | Verdict unsound for Q2_0 |
| "P2P works on MI50" | Both sources are **Intel X99 / Gen4**; **no X399 report exists** | Our P2P path is unproven, not established |
| 4× MI50 = $800–1,600 | Card is **$200–250** ⇒ $800–1,000 | Card #2 is cheaper than any software workaround |
| 48 t/s single-card (headline) | **One source**, ~30 % above the other two (36.0 / 36.8) | Not a target |
| "3070 prefill +380 %" | Recomputes to **+284 % … +328 %** from the digest's own table | TTFT −73 % does hold |
| Vulkan 3.8× slower | **3.44×** (ROCm runs the 27B at 20.2, not 18.4) | — |

---

## Four levers already in our log that we never tried (self-audit of Q61–Q114, 2026-11-08)

The Q61–Q114 range had never been coverage-checked (Part 16 covered only Q1–Q60). Audit found these
retrieved, logged, and then never adopted — all free, all untested on our box:

| Lever | Source | Expected | Note |
|---|---|---|---|
| **Prefill-only ubatch** — raise ubatch for prompt processing only, "up to 2× prefill in VRAM-constrained cases" | discussion **#23262** | up to +2× prefill in tight VRAM | We run one `-ub 1024` for both phases. Directly attacks our prefill limit and our prefill-card budget |
| **`-sm cost`** — cost-based split, "+3–4 % faster TG" | discussion **#26922** | +3–4 % decode | Our rig is exactly the heterogeneous + hybrid case it targets |
| **gfx906 rocBLAS solution table** — "+9–24 % prefill, measured" | xxDoman/strata-mi50 | +9–24 % prefill | Someone running our card; we have never tried a Tensile solution table |
| **`--moe-cache-cpu-share`** (PR #30966) — runs *missed* experts on CPU; `--cpu-moe` + `--moe-cache-mib` was **2.2× faster than `--fit`** in the author's run | #30966, #30594 | unknown on ours | Our cache sweeps never varied what happens on a miss |

Also folded in (Part 17 §84): X399 *is* P2P-proven — with NVIDIA cards (club-3090 #921, 4× 3090:
prefill **+74.7 %**, decode **+7.7 %**), so the missing evidence is MI50-specific, not chipset-specific;
expert weights over PCIe retain **58 %** (23.3 GB/65 t/s vs 1.6 GB/37.5, #26448) — the ceiling for any
streamed-expert scheme; layer split on 2× 3090 costs decode **131.4 → 39–76 t/s** (#2038); and Docker
adds **0 %** overhead (308/572 identical acceptance), which retires a standing worry about our harness.

---

## RTX 3070 `gpu-unlock` — installed and staged 2026-11-08 (activates on next boot)

| Item | State |
|---|---|
| Source | `Zagitta/gpu-unlock` **v2.0.0**, cloned to `~/src/gpu-unlock` |
| Card support | `recipes.c` line 423 has `GA104(0x2484)`; our card is **`<pci-43>` `[10de:2484]`** |
| Mechanism | **Standalone kernel module loaded from initramfs before `nvidia` binds** — writes SS0 `0x88888888` + IMLA4 and does an FLR. **Not** a patched driver, **not** a VBIOS flash; nothing to redo when the driver updates |
| Installed | DKMS `gpu-unlock/2.0.0` for `7.0.0-42-generic` (MOK-signed); firmware `16` blobs in `/usr/lib/firmware/gpu-unlock/610.43.03/` incl. `gsp_ga10x.bin`; initramfs-tools drop-ins; licenses |
| Opt-in | `gpu_unlock.targets=<pci-43>` — **targets only the 3070**, not `all` |
| Verified pre-boot | module present in `lsinitramfs` output; 18 firmware paths in the initramfs; param present in **3** `grub.cfg` entries |
| Recovery path | GRUB menu is now **visible, TIMEOUT=3** (was hidden/0). Edit the `linux` line, delete `gpu_unlock.targets=…`. Config backup at `/etc/default/grub.bak-pre-gpuunlock`. Full removal: `sudo dkms remove -m gpu-unlock -v 2.0.0 --all`, drop the cmdline param, `sudo update-initramfs -u` |
| Secure Boot | **disabled / Setup Mode** — unsigned-module loading is not an obstacle (module is MOK-signed anyway) |

**Expected gain on this box: ~0 on decode.** The project's own workload table says *llama.cpp / Ollama with
quantized GGUF: 0–15 %, mostly at long context*, **decode: no change**, INT8/FP8/INT4: no change. Our decode is
Q2_0 → MMQ/int8, so the unlock's only possible contribution is **prefill** — and only if the path runs
FP16/BF16 GEMM. Treat any post-boot prefill delta as needing a clean A/B, which must **not** straddle the
reboot (power state changes, per the arm-matching rule).

**Verify after boot:** `journalctl -k -b | grep gpu_unlock` · `lspci -nnk -s <pci-43>`.
**Suspend** powers the card off and resets the selectors; the module re-unlocks on resume by default
(`gpu_unlock.resume=0` disables that). **Hibernation is not covered.**

---

## Full-context envelope on one MI50 (2026-11-08)

**Measured:** at 73,728 ctx with MTP n3 the card has **8 MiB spare** (32,744 of 32,752 MiB); without
the draft, 2,753 MiB spare. MTP costs **+2,745 MiB**. KV+indexer+recurrent measured 2,272.6 MiB at
73,728 cells ⇒ **~31.6 KiB/cell** if that log was f16, ~16.9 KiB if q8 (our config uses q8 KV; the log
does not record its type).

**The exchange rate — the number that answers "250 K":** one expert layer moved to CPU frees ~675 MiB,
which buys **~22,000 tokens** of context at f16 KV or **~41,000** at q8.

| Target | Extra VRAM | `-ncmoe` | decode cost |
|---|---:|---|---|
| 128 K | ~1.5 GiB | 8 | −3…6 % |
| **256 K, no draft** | ~3.0 GiB | **11** | −8…15 % |
| **256 K + MTP** | ~5.8 GiB | **15** | **−14…27 %** |

**Costs beyond memory:** ~**20 minutes** to prefill a full 262,144-token prompt at our 218 t/s; `-ub`
must drop to 512 above ~90 K or FA runs out of workspace; VRAM is allocated for the whole `-c` whether
used or not, so long-context means a second config, not a setting; **quality at 256 K is unmeasured**.

**A software gap matters more than capacity.** `Martin1701/MI50-llama.cpp` (on `mx-llama.cpp`) runs a
dense 27 B Q8_0 on the same card at **22.8 / 22.0 / 20.4 t/s at 2k / 16k / 64k — 90 % of decode speed
retained to 64 K** — via a **GQA6 decode-attention** kernel, and reaches **114,688 ctx**. We lose far
more speed with depth on a model whose KV is *cheaper per token* (12 of 48 layers are full attention).
That is fixable in software, and the fork family names our architecture.

**The failure mode to test before trusting any long-context number:** on 3× MI50 running this same
model, a broad prompt (system + tool schemas) collapsed prefill from ~30 t/s to 2–3 t/s with the GPUs
idle — page faults on a disk-backed model. **Fix: `--load-mode none --lazy-mode off`.** We run
`-lm mmap -lzm on`, and our fixed-shape fixtures cannot expose this. Test both ways.

**Verdict:** 256 K is reachable at −8…27 % decode, ~20 min prefill, and unproven quality. The 2-minute
settler is a load test at `-c 262144` reading the allocation lines — no tokens needed. **Card #2 makes
all of this free**, which remains the efficient path.

---

## Natural conversation inside OMP: the real cost model (2026-11-08)

Measured from our own turn files at 73,728 tokens with MTP n3: **turn 1 cold = 68,267 tokens / 313 s;
turn 2 = 60 new tokens / 1.2 s; turn 3 = 85 new tokens / 1.4 s.** Steady-state conversation is already
near-optimal — **~1.3 s of prefill per follow-up turn, decode at 29.88 t/s**.

**The whole risk is prefix invalidation.** A single changed system prompt costs a full reprocess: the
one measured case re-evaluated 29,956 tokens in **16.8 s** at 1,781 t/s with `f_keep = 0.186`. At our
68 K that reprocess is **~313 s**.

| Trigger | Rescuable? |
|---|---|
| System-prompt change (agent switch, tool-schema edit) | **No** — reconstructs the entire history |
| Dropping reasoning from history | **No** |
| `--cache-reuse` | **Wrong tool, and unsupported for recurrent models** (ggerganov) |
| Context checkpoints (`--ctx-checkpoints`) | **No** — llama-server logs "forcing full prompt re-processing … hybrid/recurrent memory" and erases them |
| `--swa-full` | no-op, non-SWA model |

Our model is hybrid/recurrent (36 of 48 layers GDN), so **no partial reprocess exists for us.**

**The one isolation mechanism:** `id_slot` passes through `/v1/chat/completions`, so main session → slot 0
and subagents → slot 1 keeps both KV caches alive. **But `-np 1` is mandatory for MTP**, so MTP
(+54–81 % decode) and per-agent slot isolation are mutually exclusive. That trade should be measured,
not assumed.

**Rules:** freeze the system prompt and tool schema for the session; pick the agent before context
grows; never drop reasoning to save tokens; do not enable `--cache-reuse`; watch `f_keep` in the log
(1.000 = prefix held; we see 1.000 on turns 2–3). Two 60-token turns cost ~2.6 s; one reprocess costs
313 s.

---

## Sweep 14 — a model that fits *and* beats ours on 7 of 9 shared rows (2026-11-08)

Full triage: `results/sweep14-model-landscape.md`. Queries Q261–Q295.

**Finding 11 — Ornith-1.5-122B is the first candidate that is both a better fit and, on shared benchmarks,
a better model than Flash-Next on this box.** MIT, 124.6 B total / **10 B active**, 256 experts × 8 routed,
48 layers of 12×(3 Gated DeltaNet + 1 Gated Attention) so **only 12 layers grow a KV cache — the full
262,144-token window costs 6.4 GB**. Quants that fit here: **unsloth dynamic from 40.4 GB**, `zephel01`
IQ3_XXS-B **51.7 GB** (KL 0.138 vs BF16; experts IQ3_XXS+imatrix, attention/delta-net/shared at Q8_0), Q2_K
53.4 GB. Measured by third parties: **42.6 t/s decode / 953 t/s @8K / 0 % SSD waits** on a *16 GB* GPU +
46 GB RAM tier (Abyss engine, NextN 71 % draft acceptance), and 31–34 t/s on an RX 9070 XT + 64 GB DDR5.
Coding, author's own single-harness table — beats Flash-Next on SWE-bench Pro **76.9 vs 43.9**, NL2Repo
51.2/45.2, CyberGym 80/78, HLE-tools 48/38, BrowseComp 78.5/75.3, WideSearch 75.2/71.8, MCP-Atlas 74.6/74.1;
trails on Terminal-Bench 2.1 81.2/83.4 and Toolathlon 70.8/71.4. **Not yet run on our hardware** — that is
experiment S14-6. Vendor numbers, one harness, one run each: treat the lead size as unverified.

**Finding 12 — "the pack must fit in host RAM" was a Strata limitation, not a hardware one.** Four other
engines (ds4, Xolotl, Abyss, Delta/DIE) stream experts from NVMe, and one of them already has a measured row
on *our* card: **DeepSeek-V4.1-Flash-1017 at 2.00 bpw = 23.0 t/s decode / 170 t/s prefill on ONE MI50 32 GB
with 62 GB RAM and 24 threads** (DSpark drafter at 0.65; 111 GB Engram table + ~258 GB on disk; gfx906 needs
local patches). Its AA v5 score of **33 is the highest of any open-weight model**, and DeepSWE 1.1 is
**77 vs Flash-Next's 58.7** on the same harness. Our 26 t/s on a 45 GB build is an engine ceiling too: the
same model runs **160–199 t/s** on a 24 GB RTX 4090.

**Finding 13 — the AA Index cannot answer "is X better than Flash-Next".** v5 shipped 2026-11-02 and
Flash-Next has **no v5 row at all** (v4 = 56). Every pre-Nov-2 number on this page is v4 scale. Compare only
inside one scale, or on shared third-party rows, or on our own task set.

### What that changes in the plan

1. **Ornith-1.5-122B @ 51.7 GB** replaces UD-IQ2_XS as the general arm's *candidate* (S14-6) — 10 B active
   vs 6 B, no 28.8 GB lazy n-gram table, near-flat KV, 40–53 GB instead of 66–75.
2. **Qwen3.8-27B Q8_0** (29.7 GB, fully resident, **22.8 t/s on one MI50, 51.8 t/s on short code with
   MTP×3**) is the zero-engineering fallback and already beats Flash-Next on SWE-bench Pro (65.5 vs 43.9).
3. **DeepSeek-V4.1-Flash-1017** is the ceiling play: best absolute score, published 23 t/s on our exact
   card and RAM, but 258 GB of downloads and gfx906 patches.
4. Small-MoE tier is for latency only: Ornith-1.5-35B-A3B **108.9 t/s**, Qwen3.5-35B-A3B ~52,
   Gemma 4 26B-A4B 65–68, Qwen3-Coder-30B-A3B 66.1 — all measured on MI50 32 GB.
