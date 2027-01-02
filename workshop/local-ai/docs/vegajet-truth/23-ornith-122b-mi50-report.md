# Ornith-1.5-122B on one MI50 32 GB + RTX 3070 + 62 GiB DDR4-3000
## Complete findings, with sources

**Compiled:** 2026-11-08 · **Revised:** 2026-11-09 after audit

> **STATUS BANNER (2026-11-09) — read this before any number below.**
> The model **has been executed on this machine**: llama.cpp in `xxdoman/llama-mi50-rocm7.2:v5` gave
> **17.59 t/s** decode at `--n-cpu-moe 22` (short burst) and **17.42 t/s** in conversation mode at 4K,
> prefill 227.2 t/s. That is **0.48× the Strata Flash-Next baseline of 36.70 t/s on the same card** — a
> comparison across *different models*, so it says "this model is slower", not "this engine is worse".
> The Strata q36 route is **built, verified and untested on the GPU**; its correctness gate has not run and
> **no Strata speed row exists**. Sections written before 2026-11-09 predate both facts; where they conflict
> with this banner and with §15/§16, the newer section wins.
>
> Corrections already applied and not to be re-litigated: expert count **256/layer** (not 128); q36 KV is
> **fp32** (≈53 KB/pos, ≈14 GB at 262K — not fp16 6.4 GB); MTP block is **Q4_K, 1296 MiB** of routed experts (1356 MiB block total; corrected 2026-11-09 from a 1266 arithmetic slip, 3 × 432 = 1296) (not 2.39 GiB);
> "MTP dead" was a **false negative** (missing `--spec-type draft-mtp`); the 68.0 t/s q36 row is the **35B-A3B**,
> not this model.

### Confidence legend

| Tag | Meaning |
|---|---|
| **LOCAL** | Measured or inspected on this machine today |
| **REPORTED** | Measured by someone else, on named hardware, in a cited source |
| **DERIVED** | Our arithmetic over cited facts; no measurement |
| **CLAIM** | Vendor/publisher claim, no independent reproduction found |

---

## 1. Executive summary

1. **The model runs in our existing build.** `~/src/llama.cpp` at `80088fa` (b12171) registers
   `{ LLM_ARCH_QWEN35MOE, "qwen35moe" }` and contains the full `LLM_TENSOR_NEXTN_*` set, so the architecture
   and its MTP speculative-decoding block both load without a fork or patch. **LOCAL** [S8]
2. **Decode here is bounded by CPU compute of the offloaded experts, not by bandwidth.** Only the *routed*
   experts are read per token: at 24 CPU-resident expert layers that is ≈0.65 GB/token, not the ≈1.9 GB a
   naive "half the weights" estimate gives. On a Zen 1 host the binding cost is the CPU's own matvec work
   (63–72 GB/s, no AVX-512), which is why our measured Flash-Next curve degrades with offload depth
   (25.98 → 21.12 t/s from `-ncmoe 10` to `-ncmoe 20`). **The 5090 offload ladder does not transfer to this
   box** — it was DDR-bandwidth-bound at 1,792 GB/s of HBM behind it; we are compute-bound at a seventh of
   that. **DERIVED / LOCAL** [S2][F1][F2]
3. **Prefill is what we lose.** Prefill copies CPU-resident experts to the GPU; our PCIe 3.0 x16 (≈15.75 GB/s)
   is the same link speed as the Gen4 x8 in the reference measurement, and their gen5 card read 628 t/s where
   the formula gives us ≈200 t/s. **DERIVED** [S6][S11][S2]
4. **Three configurations exist**, in order of risk: single-MI50 llama.cpp (recommended first), MI50+3070
   expert split (large potential gain, cross-vendor correctness risk), and Abyss (fastest engine, but it has
   no layer split and no documented gfx906 path, so the 3070 is unusable there). **Strata is not a fourth option on
   this card**: its Ornith engine is excluded from gfx906 builds upstream (§12c). **REPORTED / LOCAL** [S13][S15][S11][S8b]
5. **Six levers are already available and untried on our box**: MTP with a confidence gate, `--moe-cache-mib`,
   `-ub 2048`, explicit `-t`, a second GPU for in-place expert computation, and Strata-family flags.
   **REPORTED / LOCAL** [S9][S6][S7][S8][S11][S14]

---

## 2. The model as it actually ships

| Property | Value | Source |
|---|---|---|
| Architecture | llama.cpp `qwen35moe`; `qwen35moe 122B.A10B IQ3_XXS` reported by the loader | [S2] |
| Parameters | 124.6 B total, **10 B active** per token | [S2][S16] |
| Experts | 256 per layer, **8 routed** + 1 shared, expert FFN 1024 wide, hidden 3072 | [S2][S13] |
| Layers | 48 = 12 groups of (3 Gated DeltaNet + 1 full attention); **only 12 of 48 keep a KV cache** | [S2][S13] |
| Attention | 32 query heads × 256 over **2 KV heads**, RoPE base 1e7 on the first 64 dims | [S13] |
| Context | 262,144 native; ~1 M with YaRN factor 4.0 (card warns short-input quality drops) | [S16][S17] |
| KV cost | **24 KB per position** FP16 → 1.6 GB at 64K, **6.4 GB at the full 262K** | [S13][S16] |
| MTP block | `blk.48`, an attention layer + MoE behind `eh_proj`; **1.27 GiB (1296 MiB: 3 × 432 MiB Q4_K routed experts; 1356 MiB block total — corrected 2026-11-09 from "1266")** in the IQ3_XXS file | [S2][S13] |
| Licence | MIT | [S17] |
| Vendor coding rows | **SWE-bench Verified 84.5 vs Flash-Next 82.8** is the credible spread; **SWE-bench Pro 76.9 vs 43.9 is very likely a harness artifact** — Qwen3.8-27B scores 65.5 on the same row and the card itself notes the Qwen chat template had to be modified |
  [S17] |

### 2.1 File sizes we will actually download  **LOCAL** (Hugging Face API, 2026-11-08) [S17]

| Quant | Size | Note |
|---|---:|---|
| `UD-IQ1_M` | 40.4 GB | smallest single file |
| `UD-IQ2_XXS` | 42.0 GB | |
| `UD-Q2_K_XL` | 44.5 GB | |
| **`UD-IQ3_XXS`** | **49.5 GB** | **the pick** — 3.06 bpw, one file, sha256 prefix `027a9a48` [S2] |
| `UD-Q3_K_XL` | 59.8 GB (10.0 + 49.8) | too tight against 62 GiB once experts are pinned |
| `UD-Q4_K_XL` | 79.7 GB (3 shards) | what Abyss documents [S13] |
| `Q8_0` / `BF16` | 132.6 GB / ≈249 GB | out of reach |

Inside `UD-IQ3_XXS` (46.10 GiB total): **routed experts 41.2 GiB**, all non-expert weights **4.9 GiB**,
including the 1.27 GiB (1296 MiB: 3 × 432 MiB Q4_K routed experts; 1356 MiB block total — corrected 2026-11-09 from "1266") MTP block. **REPORTED** [S2]

Also published: `zephel01/Ornith-1.5-122B-IQ3_XXS-16G64G-GGUF`, **51.7 GB at 3.32 bpw**, built specifically for a
16 GB GPU + 64 GB RAM — routed experts IQ3_XXS+imatrix, attention/delta-net/shared experts kept **Q8_0**, MTP
block Q4_K. **KL 0.138 vs BF16** against 0.039 for UD-Q4_K_XL and 0.285 for stock IQ3_XXS. **REPORTED** [S21]

---

## 3. Target hardware and what fits

| Component | Ours | Consequence |
|---|---|---|
| GPU 1 | AMD Instinct MI50 32 GB, gfx906, ≈1,024 GB/s HBM2, **no matrix cores** | only dp4a/MMQ integer paths; HIP is 8.7× Vulkan here [S9] |
| GPU 2 | NVIDIA RTX 3070 8 GB, ≈448 GB/s | CUDA backend only; cross-vendor access needs a specific toolkit [S11] |
| CPU / RAM | Threadripper 1920X (Zen 1, AVX2, no AVX-512), **62 GiB DDR4-3000, ≈63–72 GB/s** per `FINDINGS.md:47` | **below** the 89.9 GB/s reference rig, so RAM-bandwidth-bound comparisons against it are optimistic [F1][S11] |
| Link | **PCIe 3.0 x16 ≈ 15.75 GB/s** | identical to the Gen4 x8 link the reference measurements used [S13][S6] |
| Free disk **LOCAL** | `/` 129 GB, `$MNT/d` 117 GB | 49.5 GB fits with room for KV and OS |

### 3.1 Expert-residency budget  **DERIVED** [S2][S13][S8]

```
VRAM 32 GB
 − dense weights + embeddings (Q8_0 in these packs)   ≈ 5.4 GB   [S13]
 − MTP block                                          ≈ 2.4 GB   [S2]
 − KV/state/buffers at 16K ctx                        ≈ 1.5 GB   [S13]
 = ≈ 22–23 GB available for expert slots             ≈ 56 % of the 41.2 GiB expert set
```

Abyss states the same arithmetic independently for a 32 GB card: **dense 5.4 GB + ~25 GB of experts
(98 of 256 per layer)**, with the remainder in a ~60 GB RAM tier so decode reads nothing from the SSD. [S13]

---

## 4. The physics, and why the flags are what they are

### 4.1 Two phases, opposite bottlenecks  **REPORTED** [S11]

| | Prefill (`pp`) | Decode (`tg`) |
|---|---|---|
| Work | all prompt tokens at once | one token at a time |
| Arithmetic intensity | high | ≈2 FLOPs/byte |
| Limited by | **compute, or getting weights to the compute unit** | **memory bandwidth** |
| Helped by | bigger batch, faster link, faster GPU | faster memory, fewer bytes per token |

Formulas from the performance-model document: [S11]

```
tg        ≈ 1 / Σ_over_devices ( bytes_read_on_device / bandwidth_of_device )
bytes/tok ≈ (A/E)·expert_bytes + dense_bytes + kv_bytes
pp_max    ≈ batch_tokens × link_bandwidth / offloaded_weight_bytes      (with --op-offload on)
```

### 4.2 The switch between them is a llama.cpp threshold  **REPORTED** [S6]

`GGML_OP_OFFLOAD_MIN_BATCH` defaults to **32**. A `MUL_MAT_ID` whose token dimension is ≥32 is offloaded to the
GPU; at 1 token it is below the threshold, so **decode computes CPU-hosted experts on the CPU** while **prefill
copies them to the GPU**. This is why `--no-op-offload` changes prefill (715→572 t/s) and leaves decode untouched
(29.35 vs 29.45 t/s) in the same experiment.

Only **routed** experts are copied per micro-batch — `sched_copy_experts` reads the router ids, marks used
experts and issues one async upload per run of consecutive experts (mainline PRs #15346 → #29943). So the
transferred volume is `distinct experts routed × expert size`, not `batch × expert size`. [S6]

### 4.3 What that means arithmetically for us  **DERIVED** [S6][S11][S13]

At `--n-cpu-moe 24`, ≈22 GB of expert weights are host-resident:

```
pp512 ceiling = 512 × 15.75 GB/s ÷ 22 GB ≈ 365 t/s
× the 55–58 % link utilisation two independent rigs measured ≈ 200 t/s
```

Their gen5 x16 card measured **628 t/s** at the same setting. The gap is the link, and it is not fixable by
tuning the GPU. The GPU idles while it waits on serial expert uploads — that is filed upstream as its own
performance finding, not as a hardware limit. [S20]

### 4.4 The full-context term we had not accounted for  **DERIVED** [S13][S16][S26]

At 262 K tokens the KV cache is not a rounding error, and it competes with the expert cache for the same VRAM:

```
KV per token (this model)         24 KB fp16  [S13]
  262,144 tokens  →  6.4 GB fp16  →  3.2 GB at q8
VRAM 32 GB  −  dense 5.4 GB  −  MTP 2.4 GB  −  KV 3.2–6.4 GB  =  17.9–21 GB for experts
```

Two consequences:

1. **At full context the expert budget shrinks by up to 6.4 GB**, i.e. roughly a third of the 22–23 GB we
   computed at 16 K. Every token additionally *reads* the KV slice, which is another term on the decode critical
   path at depth.
2. **There is a hard failure mode**, measured on another card: a 235B MoE at `--n-cpu-moe 88` with a 262,144
   context needed **25,568 MiB for KV alone and `cudaMalloc` failed**; the same model fitted only at a reduced
   context. [S26]

So any claim about "262 K support" must state the context it was measured at. Our own prior finding agrees: the
digest already records that our 26 → 36.7 t/s numbers were taken at specific depths and that decode decays with
generated length.

---

## 5. Measured reference data (all from other rigs)

### 5.1 The offload ladder on a 32 GB card  **REPORTED** [S2]

RTX 5090 32 GB, `UD-IQ3_XXS` (46.10 GiB), `-ngl 99 --n-cpu-moe N`, single stream, VRAM capped at 28,700 MiB:

| `--n-cpu-moe` | tg128 t/s | pp512 t/s | VRAM peak |
|---:|---:|---:|---:|
| 34 | 34.3 | 292 | 17.9 GiB |
| 32 | 37.1 | 468 | 19.8 GiB |
| 30 | 39.3 | 502 | 21.7 GiB |
| 28 | 41.9 | 540 | 23.7 GiB |
| 26 | 43.7 | 583 | 25.6 GiB |
| **24** | **47.6** | **628** | **27.3 GiB** |
| 22 | 51.0 | 679 | 29.0 GiB |
| 20 | 54.9 | 742 | 30.6 GiB |

The report's own warning: **"n=24 is a headroom choice, not a measured peak — n=22 and n=20 are faster on a
short prompt"**, and the ladder stopped at a VRAM cap, not at a decode inversion. [S2]

Depth behaviour, same file at n=24: tg128 **47.63** empty → **46.24** @8K → **45.66** @32K (96 % held);
pp16384 595.1; derived TTFT for a 16K prompt ≈27.6 s. [S2]

### 5.2 Other hardware, same model

| Rig | Quant | Setting | Decode | Prefill | Source |
|---|---|---|---:|---:|---|
| DGX Spark 128 GB | `Q6_K` | llama.cpp + MTP | 29–31 t/s | ~1,100 t/s | [S2-side ref: sxuff] |
| 24 GB GPU + 32 GB RAM | IQ3-class | llama.cpp | ≈22 t/s real coding | n/r | [S20-side: r/LocalLLM] |
| 16 GB GPU + 46 GB RAM tier | `16G64G` 51.7 GB | Abyss, NextN on | **42.6 t/s** (71 % drafts) | 953 t/s @8K | [S21] |
| RX 9070 XT 16 GB + 64 GB DDR5 | same | Abyss | 31–34 t/s | — | [S21] |
| RTX A2000 Laptop 8 GB + 64 GB | same | Abyss v1.3.77 | 15.8 t/s | 16 t/s | [S13] |
| RTX 5090, pool 1.45 GB | same | Abyss v1.3.82 | 45.5 t/s | **356 / 347 t/s** (2K/8K) | [S13] |
| R9700 32 GB + iGPU lane + 94 GB | `UD-Q4_K_XL` | Abyss, no MTP | **41–43 t/s** | 359 t/s @575 tok; **1,348** @8K | [S13] |
| same | same | Abyss, NextN drafts | **59 code / 50 prose** | — | [S13] |
| RTX 5090 | `16G64G` | Abyss, NextN | **116 t/s** (75 % accept) | — | [S13] |
| 4× R9700, 128 GB DDR4-2133 | `UD-Q6_K_XL` fully resident | llama.cpp ROCm | **32 t/s** | 230 t/s | [S19] |

### 5.3 The 32 GB + 64 GB RAM recipe class  **REPORTED** [S3]

RTX 3090 (24 GB VRAM), llama.cpp b11757, 32K context:

| GPU + RAM | Quant | `--n-cpu-moe` | Threads | Decode | Peak RAM |
|---|---|---:|---:|---:|---:|
| 24 GB + 64 GB | `Q3_K_XL` | 36 | 16 | 26.26 t/s | — |
| 24 GB + 128 GB | `Q4_K_XL` | 38 | 16 | 15.50 t/s | — |
| **32 GB + 64 GB** | `Q4_K_XL` | 33 | 14 | **30.42 t/s** | 50.40 GiB |
| **32 GB + 64 GB** | `Q3_K_XL` | 27 | 14 | **30.24 t/s** | 30.23 GiB |

Their host measured **48.7 GB/s** memory bandwidth with the explicit caveat that consumer desktop RAM may be
slower — **ours measures ≈63–72 GB/s**, above their 48.7 GB/s but well below the 89.9 GB/s reference rig, so the
memory term helps us a little and the **Zen 1 CPU's matvec of the offloaded experts, not bandwidth, sets the
decode floor** (§4.3). [S3][S11][F1]

---

## 6. Configuration A — single MI50, llama.cpp (recommended first)

### 6.1 Command

```bash
M=~/LocalAI-models/ornith122b/Ornith-1.5-122B-UD-IQ3_XXS.gguf
BIN=~/src/llama.cpp/build/bin/llama-server

# first light — does it load, and how fast with no tuning
"$BIN" -m "$M" -ngl 99 --n-cpu-moe 38 -c 16384 -fa on -t 16 -ub 2048 -b 4096 \
       --jinja -np 1 --host 127.0.0.1 --port 8080

# the sweep that matters: lower N until ~1 GB of VRAM is free, watch tg and pp each step
# 34 32 30 28 26 24 22

# once the optimum is known, add speculative decoding and the expert cache
"$BIN" -m "$M" -ngl 99 --n-cpu-moe 24 -c 16384 -fa on -t 16 -ub 2048 -b 4096 \
       --jinja -np 1 --moe-cache-mib 4096 \
       --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.6
```

### 6.2 Why each flag exists

| Flag | Value | Evidence |
|---|---|---|
| `--n-cpu-moe` | start **38**, walk to 22 | 38 is the published starting point for this model on a **32 GB card**; the ladder gained 2–4 t/s per two-layer step [S12][S2] |
| `-ub` / `-b` | **2048 / 4096** | `-ub 2048` vs `512` = **+59 %** prefill, because expert uploads happen once per micro-batch [S6]; `-b 4096 -ub 2048` is the recommendation for prompt-heavy single-user MoE [S20b] |
| `-t` | **explicit**, 16 | with no `-t`, llama.cpp picked 128 threads on a 31-CPU container → **2.5 t/s**, against **15.9 t/s** at `-t 32` [S3] |
| `-fa on` | on | dp4a/MMQ integer kernels that matter on gfx906 exist only on the HIP path [S9] |
| `--moe-cache-mib N` | after the sweep | **present locally** in `llama-server`: *"GPU cache size in MiB for the MoE experts kept in the CPU, split among GPUs like `--tensor-split`"*, added by upstream PR #29887 (2026-10-07), default 0 **LOCAL** [S8]; published gain class **+84 %** decode [S7] |
| `--spec-type draft-mtp` | `n-max 2` | MI50 sweep — **but on the 35B-A3B, not the 122B**: n-max 1→68.2, **2→70.2**, 3→67.9, 4→66.2, 6→59.0 t/s [S9]. Treat the *shape* of the curve as transferable, not the values |
| `--spec-draft-p-min` | ~0.6, tune | **without the gate, speculative decoding measured slower than none on creative text; with it, a large win** — the effect is a sign reversal, not a value [S12] |
| `--no-mmap` | test both | copying weights into RAM instead of mapping: leaving mmap **on** cost 82 % of prompt-reading speed on a 397B; precondition is that the quant fits in RAM [S12] |

### 6.3 What not to do

- **`--cpu-moe`** (all experts to CPU): **5.3 t/s vs 75.9 t/s** for a surgical split, same card, quant and
  context — it frees ~20 GB of a 24 GB card and wastes it. [S4]
- **Two `-ot` flags**: deprecated; the second silently sends *all* matched experts to the last target. [S4]
- **Leaving auto-fit on** while tuning placement by hand — disable with `-fit off`. [S22]

### 6.4 Expected result  **DERIVED**

**No trustworthy decode prediction for this box exists yet.** A peer estimate puts it at **15–25 t/s at 262K
context** [F3]; the 5090 ladder's 47–55 t/s does **not** transfer because that rig was bandwidth-bound while we
are Zen 1 compute-bound (§4.3). Prefill remains link-bound at ≈200 t/s by the formula. Against the current
baseline (36.7 / 286) that would be **a decode regression at full context** — which is why the acceptance gate in
§11 must run before anything is declared a win.

---

## 7. Configuration B — adding the RTX 3070

Three mechanisms exist and they are not interchangeable.

### 7.1 Expert split to the second GPU, in-place computation (the mechanism that worked)

The strongest measured second-GPU result was **not** a layer split. On a rig where a second device held the 18
overflow expert layers, with the *same physical memory*: [S11]

| Where the 18 overflow layers live | pp | tg |
|---|---:|---:|
| System RAM, copied over the link each batch | 299.1 | 22.93 |
| Second GPU, `vulkan-cuda` | 352.1 | 34.35 |
| Second GPU, `rocm-cuda` | **497.5** | **36.13** |

**+66 % prefill, +58 % generation**, because the bytes stopped crossing the link. The converse also holds and is
just as important: **when a model fits one card, adding the second one cost 3×** (258 → ~85 t/s on a model that
fit). [S11] Ours does not fit, so the second device is worth using.

### 7.2 The naive version, measured, is disappointing

Moving expert FFNs to a slower second GPU via `-ot …=Vulkan1` gave **38.20 t/s vs 35.20 t/s** with CPU offload —
**+8.5 % only**, and the author's conclusion: *"the PCIe/Vulkan overhead added over CPU offload incurs such a
penalty that the whole idea was not feasible… MoE offload to CPU is about as fast as using the second GPU."*
[S5] Our pairing is harder still: HIP primary and CUDA helper are **two different backends**, not two Vulkan
devices.

### 7.3 Cross-vendor single process — exists, with a correctness warning

`daimonionnn/multi-gpu-llm-toolkit` runs **AMD ROCm/HIP or Vulkan together with NVIDIA CUDA in one
`llama-server`**, no RPC. `rocm-cuda` is described as "usually fastest; most driver-sensitive". **Its own
warning: splitting a model across two ROCm devices corrupts output silently — use Vulkan to split.** [S11]
Separately, a Vulkan multi-GPU layer split on two Intel Arc cards lost **~35 % decode and degraded over repeated
runs**. [S20c]

### 7.4 Strata-family expert tiers

`--expert-cache-device{1,2,3} N|auto` fills helper cards with expert caches; "[quote removed]";
**helpers serve decode only, prefill stays on the primary**; no peer-to-peer is required — results return through
private pinned host buffers. [S15]

Measured: **2× RX 6900 XT, PCIe 4.0 x8, IQ3_S — 40 t/s before the fix (primary waiting 43 ms per verify window),
66 t/s after (19 ms), +65 %.** `--remote-expert-opt` gave **+63 % mixed / +132 % code** on dual RTX 4090 and
+28 % / +63 % on 5090+4090. An RX 6800 + RX 6600 pair went 37.5 → 40.6–44.2 t/s. [S15]

Caveats: the helper tier is **CUDA-helper-only** in the shipped code; `--remote-expert-opt` switches
`--pipeline-windows` off (they are alternatives); and **the CUDA0 expert-cache hit path is documented as producing
outputs that diverge from cache-off runs** — "treat performance as experimental until the generated tokens are
validated". [S15]

### 7.5 Order of work for B

1. Correctness probe: same prompt, greedy, **compare token identities** against configuration A.
2. `--moe-cache-mib` on the primary (cheap, no cross-vendor risk).
3. `-ot` of chosen expert blocks to `CUDA0`.
4. Cross-vendor runtime (multi-gpu-llm-toolkit) or the Strata hybrid branch — last, because it is the only step
   that can break silently.

---

## 8. Configuration C — Abyss (fastest engine, cannot use the 3070)

Strata-derived, documents `qwen35moe` explicitly, and is the only engine here with per-layer validation against
llama.cpp (`GLM_CB_DIR`, KL 0.024–0.026 against llama.cpp's CPU backend, i.e. at the quantisation noise floor of
0.027–0.029). [S13]

**Measured, R9700 32 GB + 8060S lane + 94 GB RAM, ROCm 10:** [S13]

| Mode | Decode |
|---|---|
| Every expert in VRAM/RAM, iGPU computing the lane | **41–43 t/s** |
| CPU computing the lane (no iGPU, i.e. our situation) | **33 t/s** |
| + engine n-gram drafts (`STRATA_DS4_SPEC=1` / `=3`) | **57 / 76 t/s** |
| + NextN block drafts: code / prose / copy | **59 / 50 / 85 t/s** (92 % / 68–74 % / 85 % accepted) |
| CPU lane + NextN: code / prose | 42 / 39 t/s |

**Prompt speed:** 575-token prompt **359 t/s**; 8K prompt **1,348 t/s**; 57.6K / 115K prompts **1,076 / 747 t/s**;
decode after a 57.6K / 115K prompt **37.9 / 34.0 t/s**. [S13]

**Why C cannot be our main path:** Abyss's own "Not yet" list includes **"a layer split"**, and its multi-GPU
expert helper is an NVIDIA-CUDA prototype, so the MI50+3070 mix is not a supported configuration. [S13][S22]

**Mandatory repack if C is ever tried:** unsloth's NextN block keeps its experts at Q8_0, which Abyss's decode
kernels refuse, so it drafts nothing until repacked:

```bash
.venv/bin/python tools/nextn_pack.py \
  --gguf <dir>/Ornith-1.5-122B-UD-IQ3_XXS.gguf \
  --out  <dir>/Ornith-1.5-122B-nextn-q4k.gguf \
  --ggml-lib <llama.cpp build>/bin/libggml-base.so     # 1.5 GB, ~2 min
```

then `"STRATA_GLM_MTP_GGUF": "<dir>/…-nextn-q4k.gguf"` in the config's `env`. [S13]

---

## 9. Lever register — every measured gain found, ranked by size

| Lever | Effect | Where measured | Applies to us? |
|---|---|---|---|
| **HIP instead of Vulkan** | **8.7×** decode (9.4 → 82 t/s) | MI50 32 GB [S9] | already HIP |
| MTP/NextN + confidence gate | 22.3 → 16.9 ms/token (59 t/s, 92 % accept) | 32 GB R9700 [S13] | **untried** |
| `--moe-cache-mib` expert cache | **+84 %** class | upstream PR #29887, 30B on a T4 [S7] | **untried**, flag present **LOCAL** [S8] |
| Second GPU for in-place experts | **+66 % pp / +58 % tg** | iGPU vs system RAM [S11] | **untried**, cross-vendor risk |
| `-ub 2048` vs 512 | **+59 %** prefill | 2× R9700 gen5 [S6] | **untried**, one flag |
| Explicit `-t` | 2.5 → 15.9 t/s | EPYC container [S3] | **untried**, one flag |
| `--pipeline-windows 2` | **+36 %** decode | 2× MI50 16 GB, Strata [S14a] | Strata-only |
| gfx906 rocBLAS solution table | **+9.6 %** prefill (500.2 → 548.2 t/s) | MI50 32 GB, Strata [S14] | Strata-only |
| `--remote-expert-opt` | +63 % mixed / **+132 % code** | dual 4090, Strata helper [S15] | CUDA primary only |
| HIP helper expert cache fix | **+65 %** (40 → 66 t/s) | 2× RX 6900 XT HIP [S15] | Strata-only |
| MTP `n-max` 6 → 2 | **+19 %** | MI50, 35B-A3B [S9] | **untried** |
| HIP-graphs build (`GGML_HIP_GRAPHS=ON`) | **+12 %** gen | MI50 [S9] | build flag |
| `STRATA_ROUTE_TAIL_SKIP=7` | +8.5 % | gfx1100, Strata [S14a] | only when the VRAM hit rate is low |
| `--adapt-async` | +6.2 % | gfx1100, Strata [S14a] | Strata-only |
| `-ub` batched prompt path (Abyss) | 16 → 356 t/s prompt | 8 GB card [S13] | Abyss-only |

---

## 10. Traps — measured negatives

- **Speculative decoding can lose.** 144 drafted / 30 accepted → 10.9 t/s in a task run; break-even acceptance is
  **≈41–42 %** (52 % accept = +15 %, 29 % = −15 %), because verifying K tokens activates the *union* of experts,
  ~2.5× for 4 tokens. [S3][S9]
- **`--cpu-moe`** = 5.3 t/s vs 75.9 for a surgical split. [S4]
- **Two `-ot` flags** collapse to the last one silently. [S4]
- **f16 KV cache is 2.5× slower** on gfx906 (no tensor cores). [S9]
- **Splitting across two ROCm devices corrupts output silently.** [S11]
- **Vulkan layer split** on some cards: −35 % decode, degrading over repetitions. [S20c]
- **Auto-fit overrides manual placement** unless `-fit off`. [S22]
- **Strata 0.1.45 on gfx906: ~13 % slower at 32K than 0.1.43.1, and different answers.** Pin versions. [S14a]
- **`STRATA_SPLIT_OWN=1` costs decode; `STRATA_PREFILL_HELP=1` does nothing.** [S14b]
- **The expert cache can be a REGRESSION on a slow single GPU.** On a GTX 1080 Ti single-GPU setup a user
  "consistently observed a regression versus a hard-disabled MoE cache path". [S32] The +84 % class of gain
  [S7] was measured where the cache fed a fast card; ours is slow, so treat the cache as an A/B, not an upgrade.
- **Full context can simply fail.** A 235B MoE at `--n-cpu-moe 88` with a 262,144 context needed 25,568 MiB for
  KV alone and `cudaMalloc` failed. [S26]
- **Tail-skip does nothing at ~100 % VRAM hit** — it only matters when the hit rate drops, which is our
  single-card case. [S14]
- **Our 100 W cap** sits below the 225 W of every MI50 number cited here; it is a deliberate thermal choice with
  a throughput price, not a hardware limit. [S14][S9]
- **Thermal**: the passive MI50 throttles at ~100 °C after ~60 s of sustained load (1725 → 930 MHz), and
  prefill-heavy runs throttle hardest. [S9]

---

## 11. Measurement protocol

1. **`llama-bench` cannot measure `--moe-cache-mib` or MTP acceptance** — it lacks the flag entirely **LOCAL**
   [S8], so time `llama-server`'s `/completion` (which is also the only way to read acceptance). [S9]
2. Record per cell: `--n-cpu-moe`, `-ub`, n-max, **acceptance %**, VRAM peak, junction temperature, and depth
   (`-d 0,8192,32768`). A single shallow number is misleading: decode holds 96 % to 32K in the reference. [S2]
3. Discard one warm-up run; use A–B–A ordering for any A/B. [S6]
4. For any second-device or cache configuration, **compare generated token identities**, not just speed. [S15][S11]
5. Acceptance gate for this box: **≥22 t/s on real coding work**, parity on the existing 20-task set, and no
   silent truncation.

---

## 12. Open questions, each one experiment

1. **Strata `pr/engine-hybrid-cuda-hip`** — can a HIP primary drive a CUDA helper (our exact pairing)? Highest
   value unverified path: the helper cache is worth +65 % and is CUDA-helper-only today. [S15]
2. Does **`--moe-cache-mib`** still pay once ~56 % of experts are VRAM-resident, or is it redundant at that point?
   [S7][S8]
3. Does raising **`GGML_OP_OFFLOAD_MIN_BATCH`** reduce batch-1 uploads on gfx906, or is 32 already correct? [S6]
4. Is **`xxdoman/llama-mi50-rocm7.2` v5** — llama.cpp b11857 with "MoE expert GPU cache and native speculative
   decoding", prebuilt for gfx906 — usable as-is? That would remove the build step entirely. **LOCAL** [S23]
5. Does the **confidence gate value** transfer from the 122B-Q4 reference to our IQ3_XXS? Tune, do not assume.
   [S12]

---

## 12a. Does anyone run this model on **Strata + an MI50**? — no, and here is exactly how close it gets

Asked directly, and the answer has four parts. **Upstream Strata does not support Ornith-1.5-122B, and no
gfx906/MI50 run of it exists in any public record found.**

| Path | Status | Detail |
|---|---|---|
| **Upstream Strata** | **not supported** | Maintainer, issue #3574 (2026-10-22): *"Ornith 122B is not in the plan for the next release, but we want to add it later."* The issue was auto-closed for missing format (explicitly "not a rejection") and reopened 2026-11-01 as a scope question. [S27] |
| **PR #1402** (`qwen35moe` in the main engine) | **closed, and 35B only** | Adds Qwen3.6-35B-A3B and Ornith-1.5-**35B**-A3B: 105 tok/s writes / 4,460 tok/s 8K prefill on a 4070 Ti, greedy tokens matching llama.cpp. **Decisive for us: "a `qwen35moe` model refuses `--peer-device`, `--layer-split` and `--expert-cache-device1..3`" — Strata cannot use the 3070 for this model even once supported.** Its prompt path is NVIDIA sm_75+ only; elsewhere a 9,800-token prompt took **113 s** vs **3.9 s** batched. It does list an `STRATA_HIP_GFX906` build among the compile-checked backends. [S28] |
| **User patch on the `qwen36` engine path** | **loads, slower than llama.cpp** | Issue #3574 comment (kirinriki7777-sys): three changes make Ornith-122B load — `kNativeHBytes` 1024→2048 (Ornith's FF 1024 needs 1168 B as Q8_K vs Flash-Next's FF 640), IQ3_XXS/IQ3_S added to `STRATA_D_FMTS`, and the MTP block's Q4_K experts. Measured on an **L4 24 GB, 53 GB RAM: 7.4–8.1 t/s at 32 K** on the hybrid path vs **64.0 t/s with all experts in an 80 GB A100**; **llama.cpp b11467 on the same card and file: 10.7 t/s.** Reason: Ornith's routing is flat, so most entries go to the CPU pool, and an Ornith expert is ~3.6 MB vs Flash-Next's ~1.7 MB. **File-layout trap: the patch fits AtomicChat's IQ3_S/IQ3_XXS, not unsloth's** — unsloth `UD-Q3_K_XL` routes through **IQ1_S (fmt 19)** and **Q3_K (fmt 11)**, which have no grouped-expert kernels ("[quote removed]"). [S27] |
| **`1314521gjy/ornith1.5-122B-on-Strata`** | **works — on a 32 GB RTX 4080 SUPER, not our card** | Ornith-122B (IQ3_S/IQ3_XXS, 50.56 GiB) on Strata's `poly` branch: prefill **851 → 2,306 t/s (+171 %)**, 8K TTFT **4.66 → 2.079 s**, decode **47.6 → 48.7–51.4** (safe) / **54.8–56.2** (turbo). Requirements: **VRAM ≥ 32 GB, RAM ≥ 64 GiB, sm_89**; the shipped binary is Windows x64 + CUDA 13.3 + sm_89, so it **cannot execute on gfx906**. Its three levers are portable in principle: `STRATA_PIN_ARENA_GIB=44` (**prefill +55.4 %**), `--prompt-batch 4800 --prompt-cache-every 0` (**+41.8 %**, TTFT −29.5 %), `--window 4 --lookup 3` (**decode +11.4 %**). [S29] |
| **`simplexai-labs/PolyStrata` PR #64** | open | "setup: add Ornith 1.5 122B (`--family ornith122`) on strata-poly" (2026-10-21 → 10-31) — a packaged route to the same thing. [S30] |
| **Strata PR #4819** | open, different model | Split serving on 0.2.7 with **RTX 3070 + 2× MI50** — our hardware shape, but Qwen3.8-Flash-Next, not Ornith. [S31] |

### 12b. So who *has* done it? Two forks, and one is a weaker box than ours  **REPORTED** [S33][S34]

"Upstream won't" is not "nobody did". Two independent projects run Ornith-122B on Strata today, and the split itself
is sanctioned: Strata issue #2186 is the maintainer's own **"A pointer for people who ask about other MoE models"**,
and the fork's own FAQ records that issue 310 was closed with *"Other MoE architectures (DeepSeek, GLM) aren't
planned: the kernels and the pack format are built around one family."* [S35]

| Fork | What it runs | Our compatibility |
|---|---|---|
| **`lapadatbogdan/ornith-122b-24gb`** — 5 patches on Strata `4b9e05a2`, branch `ornith-122b-24gb` | Ornith-122B on **one 24 GB GPU + 32 GB RAM, ROCm**, `unsloth UD-IQ2_XXS` (42.0 GB): **~40 tok/s on real coding, ~22 typical, 26 t/s with 4 K of code in context, 407 tok/s prompt on an 8,886-token prompt** | **closest match that exists.** Their box: RX 7900 XTX, **i7-7700K (4 cores), 32 GB DDR4-3200, PCIe 3.0 x16**. Ours is strictly better on VRAM (32 vs 24 GB), cores (24 vs 4) and RAM (62 GiB vs 32) at the same PCIe generation. **gfx906 untested by them** — that is the integration risk |
| **`aflin/momoe`** ("More MoEs", MIT, the home of PR #1402) | Ornith-122B on its own `momoe-cuda` engine: **19.2 t/s on a 4070 Ti 12 GB + 63 GB RAM, 33.2 t/s on a DGX Spark with MTP, 19.8 on an M1 Ultra** | **no ROCm path** — "Linux with NVIDIA, and Apple Silicon Macs"; "Windows and AMD or Intel cards may work, but need help from people who run them" |
| `simplexai-labs/PolyStrata` | 927 stars, pushed 2026-11-07, lists Flash-Next, GLM-5.3, DeepSeek V4, Qwen3.6, **Ornith 1.5**, Gemma 4 | a rebranded continuation, not a GitHub fork; gfx906 undocumented |
| `webzone/strata-gfx906` | gfx906/wave64 port with MI50 layer-split, 2,930-line `docs/GFX906.md` | the gfx906 layer, but Flash-Next-shaped |
| `RandoTeam/StrataRealLowVRAM`, `Maxritz/Strata-rocm`, `zapabob/Strata` | 4 GB WDDM fork; a ROCm model-support matrix; a 21-star general fork | supporting evidence only |

**The 24 GB result also settles the decode argument.** Their words: *"about half of each token's time was the CPU
computing the experts that do not fit in VRAM, and that work is **compute-bound, not memory-bound** (about 11.6 GB/s
out of the 44 GB/s the RAM can give)."* Their winning lever is **`STRATA_Q36_SPLIT=1`** — ≈60 % of the CPU-side experts
copied from *pinned* RAM and computed on the GPU while the CPU does the rest, plus a 512 MB LRU
(`STRATA_Q36_SPLIT_CACHE_MB=512`): **22–25 → 39–41 t/s**. `STRATA_Q36_LOOKUP=1` (drafts copied from context, 92–99 %
accepted) gives 35–37 t/s on file edits and is 13 % slower on new code. [S33]

That **confirms the peer correction in §13 item 2** and makes the earlier 15–25 t/s estimate pessimistic: if the
binding term is CPU compute and our CPU has ~6× their cores, their 22–25 typical is a floor, not a target.

### 12c. …and on gfx906 specifically it is **blocked upstream, by design**  **LOCAL**

The gfx906 question is not open — it is answered inside our own build tree, and the answer is no:

| Check | Result |
|---|---|
| `~/src/strata-0.2.12/build-gfx906/strata --families` | prints **`qwen4exp`** only. No qwen35 family. |
| `CMakeLists.txt:955` (library) / **`:958` (gate)** | `add_library(strata_qwen35 …)` sits inside **`if(NOT STRATA_HIP_GFX906)`**. The source comment gives the reason with issue numbers: *"Not on gfx906 (**#3172, #3271**): it calls cuBLAS entry points the wave64 compat layer does not map (`cublasSgemm`, `cublasGemmStridedBatchedEx`) and its kernels assume 32-lane warps"*. **Both issues are closed**, and #3172 was closed by *adding this guard* — the exclusion is the fix |
| What does build for q35 on gfx906 | only **`strata-q36ref`**, a *resident reference tool* — and 42 GB does not fit in 32 GB |

So the 5-patch fork ports nothing to wave64: its patches add expert kernels and the CPU/GPU split, on an **RDNA3
(wave32) RX 7900 XTX**. Taking that route on the MI50 means **porting the q36 engine to wave64 plus the cuBLAS mappings** — an
upstream-level project, not a config change. Both cited issues are **closed**, and how they closed matters:
**#3172 (closed 2026-10-24)** was the gfx906 build failure (`cublasSgemm` / `cublasGemmStridedBatchedEx` undeclared in
`q36_engine.cu`, plus `cuda.h` in the nvfp4 MMQ target) and it was closed **by adding the `if(NOT STRATA_HIP_GFX906)`
guard** — qwen35 is *excluded* so the rest builds. It was **not ported**. **#3271 (closed 2026-10-24)** is an install
report that only cross-references #3172. So the exclusion is a settled, documented decision with no work in flight.

**What this changes in our plan.** Three routes, and only one of them is a config:

| Route | Status |
|---|---|
| **llama.cpp + `UD-IQ3_XXS` / `IQ3_XXS-B` on the MI50** | **the route.** Zero fork, arch already in our build, MTP + expert cache present |
| Strata + Ornith on the MI50 | **blocked**: the q36 engine is excluded from gfx906 builds by upstream (#3172, #3271) |
| Strata + Ornith on the 3070 (CUDA, sm_86) | builds in principle — the q36 engine is CUDA-allowed — but **8 GB of VRAM against a 42 GB model**: dense weights alone are ~4.9 GiB, leaving ~2.3 GB for expert slots, so decode collapses onto the CPU and PCIe. Strictly worse than the MI50 path |

Strata-with-Ornith stays worth watching — it reaches 39–41 t/s on 24 GB of RDNA3 — but on this card it is a porting
project, not an install.

---

## 13. Corrections applied after peer review (2026-11-08)

Six statements in the first draft of this document were wrong or unsourced. They are corrected in place above and
listed here so the error is auditable rather than silently edited out.

| # | Was | Now | Why |
|---|---|---|---|
| 1 | "triad 89.5 GB/s measured on this box" | **≈63–72 GB/s** (`FINDINGS.md:47`); the 89.9 GB/s figure belongs to a *different* rig (dual-DDR5-7400) and was mis-attributed | no local record supports 89.5 |
| 2 | "≈47 t/s decode, DDR-bound at 1.9 GB/token" | **CPU-compute-bound**; only routed experts are read (≈0.65 GB/token at 24 CPU layers); the 5090 ladder does not transfer; peer estimate **15–25 t/s at 262 K** | a naive "half the weights" read overstates the RAM term; our own Flash-Next curve (25.98 → 21.12 t/s from ncmoe 10→20) shows a compute-shaped degradation |
| 3 | "baseline 26 t/s / 213 t/s prefill" | **36.70 / 286.0 at 65,535 ctx** (Strata), llama.cpp MTP **27–30 t/s at 68 K** | `results/benchmarks.md:876` is newer than the numbers quoted |
| 4 | no full-context analysis | new **§4.4**: KV is 3.2 GB (q8) / 6.4 GB (fp16) at 262 K and **displaces expert residency**; a 235B run failed `cudaMalloc` needing 25,568 MiB for KV at 262,144 | the context term was missing entirely |
| 5 | MI50 MTP sweep presented for the 122B | flagged: that sweep (70.2 t/s at n-max 2) is **Ornith-1.0-35B-A3B** | [S9] production model was the 35B |
| 6 | vendor SWE-bench Pro quoted at face value | **Verified 84.5 vs 82.8 is the credible row; Pro 76.9 vs 43.9 is likely a harness artifact** (Qwen3.8-27B scores 65.5 on it; the card notes a chat-template patch) | internal inconsistency in the vendor table |

| 7 | "#3172 / #3271 are open issues describing the blockers" | **both closed 2026-10-24**; #3172 was closed *by adding the guard* (qwen35 excluded so the rest builds), not by porting; #3271 only cross-references it | issue states read from the GitHub API, not inferred from the closed-code comment |

| 8 | "MTP unavailable / dead on every build" (2026-11-08 first-light) | **MTP untested** — the sweep passed no `--spec-type draft-mtp`; `src/llama-model.cpp:4084` sets `TENSOR_SKIP` on `blk.48.*` unless `load_mtp`, which `common/common.cpp:1720` sets only from that flag | the "unused … ignoring" log lines were a skip, not a missing arch — a **false negative** corrected 2026-11-09; speculative decoding is still an open lever |
Provenance: items 1–5 were raised by the peer session reviewing this work with the user's authority; each was
re-checked against the local records before editing.

---

## 13. Sources

| # | Source | Date | Used for |
|---|---|---|---|
| **S2** | `witcheer/rtx-5090-benchmarks`, report `ornith-1-5-122b-ud-iq3-xxs.md` (Hugging Face dataset) | 2026-10-25 | file identity, offload ladder, depth sweep, quality board |
| **S3** | `majorminorlabs/cuda-recipes` → `005-ornith-122b-offload` (README, RESULTS) | 2026-10 | 32 GB + 64 GB recipe rows, thread cliff, MTP negative, OOM boundaries |
| **S4** | `Forge-the-Kingdom/inference-serving-recipes` → `llama.cpp/surgical-moe-ot-offload.md` | 2026-05 | `-ot` vs `--cpu-moe` (75.9 vs 5.3 t/s), regex forms, flag gotchas |
| **S5** | llama.cpp discussion **#22183** "MoE offload to second (slower) GPU rather than to CPU" | 2026-04 | second-GPU expert placement +8.5 %, direction of `--n-cpu-moe` vs fit |
| **S6** | llama.cpp discussion **#31450** "Op offload with `--n-cpu-moe`: prompt speed implies more than PCIe bandwidth" | 2026-10-31 → 11-08 | `GGML_OP_OFFLOAD_MIN_BATCH=32`, selective routed-expert copy, `-ub` +59 %, PR #29887 |
| **S7** | llama.cpp discussion **#28248** (expert-cache RFC, +84 %) and PR #27861 / #29887 | 2026-08 → 10 | expert-cache mechanism and gain class |
| **S8** | **Local**: `~/src/llama.cpp` @ `80088fa` (b12171) — `src/llama-arch.cpp`, `src/models/qwen35moe.cpp`, `common/arg.cpp:2748`, `llama-server --help` | 2026-11-06 | `qwen35moe` + `LLM_TENSOR_NEXTN_*` present; `--moe-cache-mib` present in server, absent from bench |
| **S9** | `DByte308/MI50` gfx906 tuning log (incl. `ornith-mtp-optimization-report.md`) | 2026-07-03 | HIP 8.7× Vulkan, MI50 MTP n-max sweep, break-even acceptance, `-t`/`-ub`/graphs gains, thermal throttle, ceilings |
| **S11** | `daimonionnn/multi-gpu-llm-toolkit` (README, `doc/performance-model.md`) | 2026-08 | cross-vendor single process, tg/pp formulas, second-GPU +66 %/+58 %, "splitting buys bandwidth", ROCm split corruption |
| **S12** | graphometer.ai, `qwen/profiles/llamacpp-qwen35-moe.txt` | 2026-08-11 | 122B-on-32GB serving shape, `--no-mmap` +82 %, `--spec-draft-p-min` sign reversal |
| **S13** | `zephel01/Abyss` → `docs/ornith/README.md`, `docs/SMALL-VRAM.md` | 2026-11-02 | engine sizing for a 32 GB card, decode/prompt tables, NextN repack requirement, "no layer split yet" |
| **S14** | `xxDoman/strata-gfx906` → `docs/benchmarks.md` | 2026-10 | real single-MI50 numbers (237.9 pp / 32.4 tg), rocBLAS table +9.6 % prefill |
| **S14a** | Strata issues #3173 (`--pipeline-windows 2` +36 %), #2523 (`--adapt-async`, tail-skip), #2932 (0.1.45 regression) | 2026-10/11 | Strata-family levers and the version-pinning hazard |
| **S14b** | Strata issue #2461 (`STRATA_SPLIT_OWN=1`, `STRATA_PREFILL_HELP=1`) | 2026-10 | measured negatives |
| **S15** | `zapabob/Strata` → `docs/SECOND_GPU.md` | 2026-10 | helper expert caches, HIP 40→66 t/s, `--remote-expert-opt` +63 %/+132 %, divergence warning |
| **S16** | canitrun.dev, Ornith-1.5-122B model page | 2026-10 | parameter counts, quant ladder, KV cost, vendor benchmark comparison |
| **S17** | `unsloth/Ornith-1.5-122B-GGUF` card + Hugging Face API file listing | 2026-11-08 | exact per-quant byte sizes, licence, vendor benchmark table |
| **S19** | llama.cpp discussion **#20013** "Bad performance of Qwen3.5-122B on 7900 XTX" | 2026-03 → 05 | 122B-A10B fully resident on 4 GPUs = 230 pp / 32 tg; AMD prefill weakness |
| **S20** | llama.cpp issue **#25859** "Offloaded-MoE prefill leaves the GPU idle waiting on serial expert H2D copies" | 2026-07-18 | the prefill mechanism we are fighting |
| **S20b** | sanmai, "[quote removed]" (Intel Arc B60, `qwen35moe` 35B-A3B) | 2026-05-08 | `-b 4096 -ub 2048` for prompt-heavy single-user |
| **S20c** | llama.cpp issue **#31261** (Vulkan multi-GPU layer split, 2× Intel Arc) | 2026-11 | −35 % decode, degrading over repetitions |
| **S21** | `zephel01/Ornith-1.5-122B-IQ3_XXS-16G64G-GGUF` model card | 2026-10 | 51.7 GB 3.32 bpw file, KL 0.138, 42.6 t/s on 16 GB + 46 GB, 31–34 t/s on a desktop |
| **S22** | `zephel01/Abyss` → `docs/MANUAL.md`, `docs/EXPERT_HELPER.md`; DocShotgun MoE-offload guide (`-fit off`) | 2026-10/11 | NVIDIA-only expert helper, `-fit off` before manual placement |
| **S23** | `xxdoman/llama-mi50-rocm7.2` Docker Hub (v5 = b11857, "MoE expert GPU cache and native speculative decoding", gfx906) | 2026-11-05 | prebuilt path that removes the build step |
| **S25** | `ikawrakow/ik_llama.cpp` issues #1699, #1765 | 2026-05 | negative: ik_llama is slower than mainline for GPU-primary MoE offload |
| **S26** | `DmNep/llm-bench-v100` → `RESULTS-qwen3-235b-2026-10-14.md` | 2026-10-14 | full-context KV demand: `--n-cpu-moe 88` at 262,144 needed 25,568 MiB for KV → `cudaMalloc` failed |
| **S27** | Niko1221/Strata issue **#3574** (maintainer reply + kirinriki7777-sys patch report) | 2026-10-21 → 11-02 | Ornith-122B status, the 3-change patch, L4 numbers, the unsloth-vs-AtomicChat layout trap |
| **S28** | Niko1221/Strata PR **#1402** (aflin) | 2026-10-07 → 11-06 | `qwen35moe` support is 35B-only; refuses `--peer-device`/`--layer-split`/expert-cache-device; sm_75+ prompt path; MTP accept 61 % |
| **S29** | `1314521gjy/ornith1.5-122B-on-Strata` | 2026-10 | working Ornith-122B on Strata `poly`, 32 GB RTX 4080S; +171 % prefill levers; VRAM ≥32 GB / RAM ≥64 GiB / sm_89 |
| **S30** | `simplexai-labs/PolyStrata` PR #64 | 2026-10-21 → 31 | packaged `--family ornith122` route |
| **S31** | Niko1221/Strata PR **#4819** (MarcoTool) | 2026-11 | split serving with RTX 3070 + 2× MI50 (Flash-Next) |
| **F1** | Local: `FINDINGS.md:47` | 2026-11-07 | Zen 1 host, **~63–72 GB/s** memory bandwidth |
| **F2** | Local: `results/benchmarks.md:876` and the Flash-Next offload curve | 2026-11-08 | current baseline 286.0 / 36.70 at 65,535; 25.98 → 21.12 t/s from ncmoe 10→20 |
| **S33** | `lapadatbogdan/ornith-122b-24gb` (5 patches + `profiles/`, `scripts/`) | 2026-11 | Ornith-122B on 24 GB ROCm: 22–25 typical, 39–41 with `STRATA_Q36_SPLIT`, 407 t/s prompt; CPU-compute-bound finding; 5 required patches |
| **S34** | `aflin/momoe` ("More MoEs") | 2026-11 | Strata fork running Ornith-122B on `momoe-cuda`: 19.2 / 33.2 / 19.8 t/s; NVIDIA + Apple Silicon only |
| **S35** | Strata issue #2186 ("A pointer for people who ask about other MoE models") + `VecSzn/PolyStrata` FAQ | 2026-10/11 | the maintainer's own pointer to forks; issue 310 refusal text |
| **S32** | llama.cpp discussion **#24528** (MoE expert-cache RFC; single-GPU regression report) | 2026-07 | the expert cache is not a guaranteed win on a slow single GPU |
| **S8b** | **Local**: `~/src/strata-0.2.12` — `build-gfx906/strata --families` → `qwen4exp`; `CMakeLists.txt:958` gate `if(NOT STRATA_HIP_GFX906)` (library at :955), reason inline; issues **#3172 and #3271 both closed 2026-10-24**, #3172 closed *by* this guard rather than by porting | 2026-11-08 | the q36/qwen35 engine is unavailable on gfx906 by design, and settled, not pending |
| **F3** | Peer session estimate (local model, `local-ai` 61057d) | 2026-11-08 | **15–25 t/s decode at 262 K on this box** — an inference, not a measurement |

**Alternative engine, rejected on evidence:** `ikawrakow/ik_llama.cpp` was tested as a candidate but its own issue tracker
records it as *significantly slower than mainline* for both prefill and generation on a GPU-primary MoE offload, and
slower again on CPU-expert offload for a comparable model — so it was not pursued further. [S25]

*S1, S10, S18 and S24 were consulted and contributed no fact used here, so they are omitted rather than padded.*

---

## 14. Current state of the work

- **Download in progress:** `Ornith-1.5-122B-UD-IQ3_XXS.gguf`, 46.1 GB total, resumable, into
  `~/LocalAI-models/ornith122b/`. **LOCAL**
- **Baseline to beat:** Flash-Next, 26 t/s decode / 213 t/s prefill at `--n-cpu-moe 10` on this MI50. **LOCAL**
- **Next action:** finish the download, then configuration A §6.1, sweep `--n-cpu-moe`, and record acceptance,
  VRAM peak, junction temperature and depth in the project benchmark file.

## 15. The Strata route (measured environment facts, 2026-11-09)

The engine question is settled empirically rather than by reading upstream's guards. All of the following were
**verified locally on 2026-11-09**, not taken from documentation:

| Fact | Evidence |
|---|---|
| Image `xxdoman/strata-mi50:latest` = release **0.2.9**, engine **0.1.55** | `docker pull` + `docker images --digests` |
| Manifest digest | `sha256:76542269a1d280341e1486cb8165a7a3a5e5c9404500d7fd09d34bbead2c470f` |
| Engine binary `/opt/strata/engine/strata` | `sha256 905c35dc…5f86f8`, **matches the published binary sum byte for byte** |
| `--families` **without any GPU attached** | `qwen4exp qwen35moe` |
| The native q36 path reads a **GGUF directly** (`--model`) | launcher flag table: "`--model` … only the native q36 path reads it" |
| **No pack is required** for this route | q36 parser takes `--model`, not `--pack`; `iq_pack --experts-bin` is optional even on the pack path |
| The binary carries IQ3_XXS kernels | `ggml_vec_dot_iq3_xxs_q8_K`, `dequantize_row_iq3_xxs`, `iq3xxs_grid` in `strings` |
| q36-only controls | `--expert-slots`, `--hybrid-rows`, `--cpu-threads`, `--mtp`, `--no-graph`, `--no-warmup`, `--expert-vram` |

**Consequences for the plan, each of which removes work someone expected to be necessary:**

1. **The gfx906 `qwen35` guard does not have to be removed.** The shipped engine already contains the family.
   Upstream 0.2.12's `if(NOT STRATA_HIP_GFX906)` at `CMakeLists.txt:948-972` is a *newer* tree than this binary
   was built from; rebuilding it and deleting the guard would re-do, worse, work that already ships. The guard's
   own comment names the two real obstacles (unmapped `cublasSgemm` / `cublasGemmStridedBatchedEx`, 32-lane warp
   assumptions) — those are the *porting* cost, and xxDoman paid it with name shims, not a kernel rewrite.
2. **The `.q36pack` size risk is moot for this route.** No 33 GB artefact has to be written to a disk with 56 GB
   free.
3. **MTP is available on this path** as `--mtp <draft count>`, so the MTP lever exists on both engines.

**One number must not be borrowed.** The widely-quoted `68.0 t/s` Ornith row in that repository is
**Ornith-1.5-35B-A3B**, not this model (`docs/engines/0.2.3.md:76-77`, rows "Ornith-1.5-35B-A3B Q4_K_M
(`qwen35moe`)" at 2 229 and 8 744 prompt tokens). Its box was also **two** gfx906 cards at a **225 W** cap. This is
the same trap as the 70.2 t/s MTP sweep in §13 item 5: a 35B-A3B figure attached to a 122B-A10B question. Any
122B expectation must come from the 122B-specific evidence (lapadat 39–41 t/s; Abyss 34–38 t/s at 57–115 K), and
even those are other people's hardware.

### 15.1 The shipped engine cannot load this file (proven 2026-11-09, static)

The family is compiled in, but our quantisation is refused at load. Two independent gates, both one line:

| Gate | Evidence | Effect on our file |
|---|---|---|
| Down-format whitelist | `d_qk()` switches over `STRATA_D_FMTS` (`src/kernels/cuda/iq_kernels.cu:850,852,3381` @ `99866a47`), which lists 20/23/42/7/6/2/3/8/13/14/40/144/146/147/148/149 — **no 18** | `d_qk(IQ3_XXS) == 0` ⇒ `native_expert_supported()` false ⇒ *"experts are IQ3_XXS/IQ3_XXS, which the native expert kernels do not take"* |
| CPU-pool buffer | `kNativeHBytes = 1024` (`include/strata/kernels/cpu/native_expert.hpp:19`) vs FF 1024 requiring **1168 B** as a Q8_K row; checked at `native_expert.cpp:219` | the host expert pool refuses the layer as well |

Both fixed by kIrInrIkI's #3574 changes, which are therefore **mandatory**, not optional. Applied to
`~/src/strata-ornith-9986` (engine commit `99866a47`): `STRATA_D_FMTS` + `X(18) X(21)`, `kNativeHBytes` → 2048, the
`CMakeLists.txt:890` gate behind option `STRATA_BUILD_QWEN35_GFX906`, and the two cuBLAS maps
(`cublasSgemm`, `cublasGemmStridedBatchedEx`) in `hip_compat/cublas_v2.h`.

**Why this is a whitelist change and not kernel work:** IQ3_XXS is already fully implemented in the engine's
kernels — `Fmt<18>` with `dot()` (`:796`), `Split<18>` (`:1037`), `dq_iq3_xxs` + `case 18` (`:2968`,`:3299`),
`NibLoad<18>`/`NibBlk<18>`/`TG==18` (`:4646`,`:4989`,`:5141`), `iq_row_bytes` case 18 (`:5312`). Only `d_qk(18)`
was missing. Details and the full site table: `results/ornith-64lane-audit.md`.

**Still open, and gating every speed number from this route:** no one has published a greedy token-equality check
for the gfx906 q36 path ("token equality not proven", xxDoman). The first GPU job is that gate against a llama.cpp
reference on this exact file, not a benchmark. Status: **build in progress, gate armed, not run** — the MI50 is
leased to another session (`results/ornith-gpu-queue.md`).

## 16. Setup — ready, untested on the GPU (2026-11-09)

Everything below is built and verified **without a GPU**. The only unproven steps are the ones that need the card:
model load, token correctness, and speed. Ordered so that the cheapest possible failure comes first.

### 16.0 Current state (2026-11-09, wrap-up)

| Tree | Commit | Binary sha256 | Verified without GPU | Tested on GPU |
|---|---|---|---|---|
| `strata-ornith-9986` (gate target) | `4280e6f` | `f96dd5ef…` | builds, families, `ldd` 0 missing | **no** |
| `strata-ornith-split-git` | `9fb41eff` | `19d451c4…` | builds, default-off split | **no** |
| `strata-ornith-perf` (P1 fp16 KV) | `826c13f` | `bfb3664e…` | **compiles** | **no, ungated** |

`run/NO-GPU-STOP` is in place for the reboot. Next GPU steps, in order: SHIPPED control → gate vs 1eed0d's f16
reference → 64K arms (user decision) → P3 kernel sweep → pack/profile/split → P1/P2. **No Strata speed row exists.**

### 16.1 Engines

| Arm | Binary / image | Identity |
|---|---|---|
| patched Strata q36 | `~/src/strata-ornith-9986/build-gfx906/strata` | sha256 `f96dd5efc8e29b6a…` (rebuilt 2026-11-09 with the ff-buffer cap and `X(12)`); earlier `c7b8736bb43d…` was missing both, 44 333 232 B, from engine commit `99866a47` + 6 patches; **runs inside `xxdoman/strata-mi50`** (0 missing libs), `--families` = `qwen4exp qwen35moe` |
| split Strata q36 | `~/src/strata-ornith-split-git/build-gfx906/strata` | awaiting the same rebuild; the same engine **+ lapadat 0001/0002/0004/0005** (git-rebased onto `99866a47`; one conflict, resolved to the upstream superset). `STRATA_Q36_SPLIT` unset ⇒ original code path, no extra allocation (`q36_engine.cu:87`). Launched by `ornith-model.sh strata-split` |
| shipped Strata q36 | `xxdoman/strata-mi50:latest` | engine `0.1.55`, binary sha `905c35dc…`; **refuses our file** (no `X(18)` in `STRATA_D_FMTS`) — kept as a 60-second negative control |
| llama.cpp fallback | `xxdoman/llama-mi50-rocm7.2:v5` | b11857; `--spec-type` carries `draft-mtp` |

Build recipe, every failure and every patch: `results/ornith-strata-build-notes.md`. The six patches are: `STRATA_D_FMTS`
+`X(18) X(21)` (load), `kNativeHBytes` 1024→2048 (load), `cublasSgemm`/`cublasGemmStridedBatchedEx` maps (link),
the `STRATA_BUILD_QWEN35_GFX906` gate (compile), `cudaDeviceGetStreamPriorityRange`/`cudaStreamCreateWithPriority`
maps (compile, found by the compiler), and the audit-documented waveform conclusion (no code change needed).

### 16.2 Run

```bash
scripts/ornith-model.sh strata        # patched q36, GGUF direct, MTP draft 1, 16K default
scripts/ornith-model.sh strata-split  # + STRATA_Q36_SPLIT=1 / SPLIT_CACHE_MB=2048
scripts/ornith-model.sh llama         # llama.cpp fallback, --n-cpu-moe 22, moe-cache, draft-mtp
scripts/ornith-model.sh status | stop
DRY_RUN=1 scripts/ornith-model.sh strata   # prints the exact command, touches nothing
```

Preflight refuses on: guard inactive, `run/TRIPPED` present, heartbeat older than 120 s, power cap > 100 W,
`MemAvailable` below 44 GiB, or a GPU lease held by another session. Cleanup is a `trap`: container down, DPM
restored, lease removed. Every flag in the script carries its provenance inline (`[measured]` / `[derived]` /
`[external]` / `[inference]`).

Why those values — and one correction that mattered: **`--expert-slots N` means N experts *per layer***, not N
layers and not N GiB (`q36_engine.cu:2902`, "slots: that many per layer"; `S = slot_bytes / per_slot` when the flag is
0 or absent, i.e. **auto**). The launcher therefore computes it from the context, VRAM 32 GB − dense 6.4 − fp16
KV(CTX) − buffers 1.1, over 49 layers × 3.445 MiB per expert: **≈137 experts/layer at 16K** and **≈58 at 262K**.
The **~21 GB pinned** tier is the same arithmetic that independent llama.cpp measurement agrees with
(`--n-cpu-moe 22` = 22/49 layers ≈ 21 GB). `-t 12` because 16 is SMT
only ~2 GB of VRAM is spare once experts are placed. `STRATA_ROUTE_TAIL_SKIP` is deliberately **not** passed: the
q36 path does not read `expert_source.cpp`, so it would be a no-op that looks like a setting.

### 16.3 GPU test queue (order is the argument)

1. **Shipped-image negative control** (~1 min): expect a load refusal naming the expert format. If it does not
   refuse, my static analysis is wrong and every later assumption needs re-checking.
2. **llama.cpp reference** (~6 min): `KVT=f16 scripts/ornith-arm-llama.sh ref 4096` — f16 so the reference KV matches q36's
   **fp32** closely enough that the comparison is about kernels, not KV type. Partial result already in hand: **17.42 t/s**
   R2 at 4K, prefill 227.2 t/s, 3 849-token prompt.
3. **Correctness gate** (~8 min): patched q36 vs that reference. Rule, in one place: sample non-empty with
   `finish_reason != length`; **first divergence ≥ 32 tokens** on c1/c2/c3/R2; **teacher-forced top-1 agreement ≥ 0.90**.
   Cross-engine exact equality is **not** required (different kernels); it *is* required for split-binary-with-SPLIT-unset
   vs the base binary, which is the same-engine check that proves the split build changed nothing when disabled.
4. Strata expert-slot sweep, then MTP, then depth (4K/32K/128K/262K ascending to reuse prefixes).
5. llama.cpp MTP (`draft-mtp` 1 and 2) and the `-t` sweep — independent of the gate, and the cheapest path to
   ~20–25 t/s if the gate is slow to pass.
6. Split arm (`strata-split`) last: a speed feature on top of an unproven engine cannot be interpreted.

### 16.3b llama.cpp HIP+Vulkan build (peer 1eed0d, CPU-only, built and listed)

Needed for the 3070 expert-holder arm; it lets one llama.cpp process see the MI50 through HIP and the 3070 through
Vulkan, which the same-backend CUDA+HIP combination cannot.

| | |
|---|---|
| Source | `~/src/llama.cpp-ornith`, tag **b11857**, commit `701fd25b3`, clean |
| Build image | `rocm/dev-ubuntu-24.04:7.2.1` + `cmake ninja-build git libvulkan-dev glslc spirv-headers glslang-tools hipblas-dev rocblas-dev` |
| Configure | `cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DCMAKE_HIP_ARCHITECTURES=gfx906 -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++` |
| Result | 759 targets, 318.75 s, **0 errors**; `~/src/llama-build/bin/` (libggml-hip.so `4cf1980a…`, libggml-vulkan.so `c2969682…`) |

Two build traps worth keeping: **CMake 3.28 rejects the `hipcc` wrapper** (must point `CMAKE_HIP_COMPILER` at
`/opt/rocm/llvm/bin/clang++`), and the ROCm dev image ships **no hipBLAS/rocBLAS dev headers** (same wall as the
Strata build in §16.1).

**Resolved — the arm is alive (measured 2026-11-09).** Inside the v5 image only `ROCm0` appears, but on the **host** with the v5 ROCm extracted (`$HOME/rocm-7.2.1-v5`, 8.4 GB, 211 gfx906 rocblas files) one process sees `ROCm0 (32732 MiB free)`, `Vulkan0 RTX 3070 (5794 MiB free)` and `Vulkan1 RADV VEGA20 (32356 MiB free)`. So a host run fixes Vulkan while keeping gfx906 rocBLAS — and `Vulkan1` additionally means the MI50 is reachable through RADV, a fallback worth remembering though HIP should win.

**Flag order is load-bearing:** override matching is first-match (`llama-model-loader.cpp:1243-1262`) and `--n-cpu-moe` appends per-layer CPU patterns at parse time, so the Vulkan override must come **first** — `-ot 'blk\.[0-4]\.ffn_(gate|up|down)_exps\.weight=Vulkan0' --n-cpu-moe 22`; reversed, the CPU patterns win and the override is inert (the regex matches exactly 15 tensors in shard 1).

*Superseded (kept for the record):* inside the `xxdoman/llama-mi50` image `--list-devices` shows only `ROCm0` —
the Vulkan backend is compiled but that image carries no loader/ICD. **The working answer is the host run** with the v5
ROCm extracted to `$HOME/rocm-7.2.1-v5` (211 gfx906 rocblas files); that keeps HIP's gfx906 assets while giving Vulkan
its ICD, which is why the arm is alive rather than dead.

**Device pin, or the override is inert.** The full argv, in order:

```bash
-dev ROCm0,Vulkan0 -ts 0.999,0.001 \
-ot 'blk\.[0-4]\.ffn_(gate|up|down)_exps\.weight=Vulkan0' --n-cpu-moe 22
```

`-sm none` is wrong: it resets `model->devices` to `main_gpu` only (`src/llama.cpp:289-303`), so Vulkan0 leaves the list
and the overridden tensors cannot allocate. `-ts 1,0` is wrong the other way: cumulative `[1,1]` plus `upper_bound`
sends **every** layer to Vulkan0. With `-ts 0.999,0.001` the cumulative split is `[0.999, 1.0]`, and the largest layer
fraction (49/50 = 0.98, `act_gpu_layers = 50`) is below 0.999, so all layers and the output stay on ROCm0 while
Vulkan0 stays registered for the 15 expert tensors (`src/llama-model.cpp:1668-1700`).

**Placement check before any measurement:** the load log must show ROCm0 as the only layer device and Vulkan0 receiving
exactly 15 expert tensors; if Vulkan0 appears in `dev_layer`, abort — the flag order or split is wrong and the numbers
would describe a different configuration than the one documented.

3070 arm as prepared (5 expert layers = 4 410 MiB against 5 795 MiB free): `-ot
'blk\.[0-4]\.ffn_(gate|up|down)_exps\.weight=Vulkan0'` with `--n-cpu-moe 22`; expectation **18.5–20.5 t/s**
(inference, not measured).

### 16.4 Open risks, stated plainly

- **Numerics unproven.** No published greedy comparison exists for gfx906 q36. The IQ3_XXS down kernels are
  template code that was written for CUDA semantics; they compile, and the whitelist now allows them, but "compiles
  and loads" is not "computes the same tokens".
- **The 122B has never run on gfx906.** First-load risk is real: `kNativeHBytes` was the CPU-pool ceiling, and there
  may be a second ceiling (arena sizing, expert stride) that only appears at 49 blocks × **256 experts** × FF 1024.
- **`--expert-slots` units were wrong once and are now settled from source** (experts per layer; 0 = engine auto).
  What remains unverified is my *estimate* of free VRAM: the engine computes the real number after weights, context
  and sessions, so the first Strata arm must compare my printed budget against the engine's placement log and the
  two must agree before a slot value is trusted.
- **262K on this path costs ~6.4 GB of KV** (the q36 path does not accept `--kv`), which displaces ~3 GB of experts
  relative to a q8 KV plan. Long-context rows must therefore run at a higher host-resident share, which is exactly
  the regime where the CPU term dominates.


| Tag | Meaning |
|---|---|
| **LOCAL** | Measured or inspected on this machine today |
| **REPORTED** | Measured by someone else, on named hardware, in a cited source |
| **DERIVED** | Our arithmetic over cited facts; no measurement |
| **CLAIM** | Vendor/publisher claim, no independent reproduction found |

---

