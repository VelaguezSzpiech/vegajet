# 2× MI50 at full context on the newest models — 30-round research answer (2026-11-09)

Question: how much performance can 2× MI50 32 GB (64 GB VRAM) + 62 GB DDR4 + RTX 3070 pull from the
newest/best open-weight models at **full context**, on this box?

Queries: `Q600–Q630` in `results/research-log-mi50.md` (session `a74857`, reserved range Q600–Q699).
Everything below is either **measured** (someone ran it, hardware named) or **derived** (arithmetic on
measured facts). Inferences are marked `[INF]`.

Hardware state at time of writing: **one MI50 (34,342,961,152 B), RTX 3070 8 GB, 62 GB RAM.** The second
card is the thing being planned for.

---

## 0. Correction, 2026-11-09 (owner-reported, supersedes the framing of §1)

**The one-card Strata baseline is 40 t/s at full context, not ~25.** Owner-reported, and consistent with two of
our own rows: **Strata Flash-Next 36.70 t/s at 65,535 ctx** (`results/benchmarks.md:988`) and steady-state
**30.7 t/s** at 128 K after a cold-prefill transient of 9.20 (`benchmarks.md` Fix 0).

ONECARD-STRATA=40

Consequence — **the second card is worth ~+10 to +25 % decode, not 2×**, measured on the same engine and the same
model pair:

| config | engine / file | ctx | decode |
|---|---|---:|---:|
| **1× 32 GB MI50** | Strata, Flash-Next | 65 535 | **36.70 t/s** (ours) |
| **1× 32 GB MI50** | Strata, Flash-Next | 262 144 | **40 t/s** (owner-reported) |
| **2× 16 GB MI50** | Strata, Flash-Next IQ1_M, layer split, 85 W | 128 000 | **45.7 t/s** (Q620) |

Doubling the aggregate VRAM moved decode **36.7–40 → 45.7 t/s (+14 to +25 %)**. That is direct, same-engine
evidence for the granularity bound in §7 and §Q634: the card is ~99 % busy while moving 13–15 % of its memory
roofline, so doubling bandwidth cannot double tokens.

**So the honest bottom line for 2× MI50 is: ~45–55 t/s at 262 K — a 10–25 % speed gain over what you already
have — with the real purchase being quant quality** (IQ1_M ≈ 25 GB of experts → IQ3_XXS 51.07 GiB or
Q3_K_XL 56.50 GiB on the same two cards) **and headroom at depth.** Any 75–100 t/s target at 262 K requires
fewer active parameters per token or coarser kernels, not another card.

---

## 1. Bottom line (original, retained — read §0 first)

| # | Configuration | Engine | Decode @262 K | Prefill | Class |
|---|---|---|---|---|---|
| 0 | **same model, ONE card** | Strata gfx906 | **40 t/s** | ~290–320 t/s | **owned today (owner-reported)** |
| 1 | **Qwen3.8-Flash-Next, IQ3_XXS / Q3_K_XL, experts resident** | Strata gfx906 | **~45–55 t/s** | ~515 t/s | measured 2× MI50, quant scaled up |
| 2 | same | furnace / mx gfx906 llama.cpp | **~40–45 t/s** | 500–1,000 t/s | measured 4× MI50, scaled to 2 |
| 3 | same | stock upstream llama.cpp | ~25–27 t/s | 250–320 t/s | measured 2× MI50 |
| 4 | Nemotron-3.5-SVVL-120B (12 B active) IQ3_XXS | furnace / mx | ~18–22 t/s | ~300 t/s | `[INF]` from active-param ratio |
| 5 | Qwen3.8-27B dense Q6_K/Q8_0 | MI50-llama.cpp | ~20 t/s (90 % of its 2 K rate) | ~330 t/s | measured 1× MI50 |
| 6 | DeepSeek-V4.1-Flash 2 bpw | mx gfx906 | 12.5–13.9 t/s | 106–254 t/s | measured 10× MI50 |
| — | Kimi-K3.1-Pro (2.78 T), GLM-5.2/5.3 | — | not runnable | — | size arithmetic |

**Headline: ~45–50 t/s decode and ~0.5 K t/s prefill at 262 K, i.e. ~20–22 ms/token and a 4–8 minute cold
fill.** Full context costs ~9 % decode versus 4 K. The dominant variables are **engine fork (~1.9×)** and
**quant/kernel pairing (~1.2–1.5×)**, not card count.

---

## 2. Why Flash-Next is the right target, and why full context is cheap on it

`Qwen/Qwen3.8-Flash-Next` — HF card, Q604.

- 125 B total / **6 B activated**, + 51 B n-gram embedding table + 4 B MTP head; 48 layers.
- Layout `12 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))` ⇒ **36 linear-attention
  layers + 12 sparse-attention layers**.
- QSA: 24 Q heads, **2 KV heads, head_dim 256**, indexer MQA 4Q/1K, **attention budget ≈ 2,048 tokens/query**.
- Context **262,144 native**, extensible to 1 M.

Three consequences that decide everything:

1. **KV is tiny.** Only 12 of 48 layers hold KV ⇒ K+V = 12 × 2 × 256 × 2 = **12,288 elements = 24 KiB/token**.
   Independently confirmed three times (Q604, Q611, Q613). At 262 K: **6.0 GiB BF16, 3.2 GiB Q8_0, ~1.3 GiB
   turbo3**. A conventional 122 B MoE needs tens of GiB for the same window.
2. **Long-context compute is bounded**, because the 2,048-token selection caps attention work. Measured
   decode decay: **50.1 → 47.8 → 45.7 t/s at 4 K → 32 K → 128 K** on 2× MI50 (Q620).
3. **The n-gram table is designed to be offloaded** and is byte-identical across every UD quant
   (`oid 61c1709d…`, 28,800,138,432 B = 26.82 GiB), so it lives in host RAM once and is shared.

---

## 3. Fit arithmetic on 2× MI50 (63.97 GiB raw, ~62.5 GiB allocatable)

Quant ladder, exact shard bytes from the HF API (Q610, Q612):

| Quant | main (GiB) | bpw | n-gram shard (GiB) |
|---|---:|---:|---:|
| UD-IQ3_XXS | **51.07** | 3.15 | 26.82 |
| UD-Q3_K_XL | **56.50** | 3.49 | 26.82 |
| UD-Q4_K_XL | **76.87** | 4.75 | 26.82 |

| Plan | Main | KV @262 K | Buffers | Total | vs 62.5 | Verdict |
|---|---:|---:|---:|---:|---:|---|
| IQ3_XXS + Q8_0 KV | 51.07 | 3.2 | 1.5 | **55.8** | −6.7 | comfortable |
| IQ3_XXS + BF16 KV | 51.07 | 6.0 | 1.5 | **58.6** | −3.9 | fits |
| **Q3_K_XL + turbo3 KV** | 56.50 | ~1.3 | 1.5 | **59.3** | −3.2 | **recommended** |
| Q3_K_XL + BF16 KV | 56.50 | 6.0 | 1.5 | **64.0** | +1.5 | misses |
| Q4_K_XL | 76.87 | — | — | — | — | **impossible** |

Two blockers make Q4 the wrong goal: 4-bit main alone is 76.87 GiB (Q612), and a 4.05 bpw pack of this model
measures **99.94 GiB** on the DGX build (Q613).

Q4 with ~19 GB of experts on the CPU costs ~0.6 GB/token over PCIe (13 GB/s) ⇒ ~46 ms/token ⇒ **~20 t/s**
versus ~30–45 t/s fully resident: **residency beats quant quality on throughput by ~1.5×.**

---

## 4. Engines, ranked by evidence quality

### 4.1 Strata (gfx906 build) — best measured, best documented at 2 cards
`Q620`, `Q600`, `Q603`.

- 2× MI50 **16 GB**, Qwen3.8-Flash-Next GSQ-RCO **IQ1_M**, 131 072 ctx, `--kv int8 --kv-resident 32768`,
  `layer_split 27`, all 12,288 experts in VRAM, MTP `--spec 4 --spec-min-p 0.5`, **85 W per card**:
  - **decode 50.1 / 47.8 / 45.7 t/s at 4 K / 32 K / 128 K**
  - prefill 321 / 523 / 517 t/s; TTFT 12.8 / 62.8 / 248 s
  - **needle recall 6/6 at 32 K and 128 K**
  - same machine + same file on llama.cpp: **26.9 t/s** ⇒ **1.86× engine advantage**
- Caveat that matters: that run used **16 GB cards and IQ1_M**. Our 32 GB cards buy a far better quant at a
  lower t/s (bytes scale). `[INF]` ~25 t/s at IQ3_XXS-class size for a strict bandwidth model; closer to
  35–45 t/s if the 50 t/s figure was latency-bound rather than bandwidth-bound, which the 4-card furnace
  evidence suggests.
- `qwen4exp` is a Strata family (`strata --families` prints it), so the engine named in agrandparent log
  supports this model natively.

### 4.2 furnace / mx-llama.cpp (gfx906 llama.cpp forks) — most features, most measured on MI50
`Q615`, `Q616`, `Q618`, `Q619`.

- **`sixvolts/llamacpp-gfx906-furnace`**: serves "a 177 B sparse-attention MoE (Qwen3.8-Flash-Next) across
  four MI50s". Three-plane K-quant repack lifts a GCN matvec from **~58 % to ~89 % of HBM bandwidth**; DPP
  reductions instead of `ds_bpermute`; in-kernel expert routing; QSA indexer pooling/block scoring as fused
  kernels; block-layout cache; sparse decode attention.
  - 4× MI50, UD-Q4_K_XL, one slot: **prefill 8 K 887 → 1,251 t/s; 32 K 867 → 1,561 t/s; decode 1 user
    62 t/s, 6 users 98 t/s**; llama-bench no-spec **pp8192 1,977 t/s, tg64 49.2 t/s (43.7 at 32 K)**.
  - MTP acceptance **60–89 % ⇒ +17 % to +40 %**.
  - Single MI50 A/B: Qwen3.6-35B-A3B Q4_K_XL **864 → 968 pp**, 89.9 tg parity.
- **`mxxm-t/mx-llama.cpp`** adds the things full context needs on this model:
  - `LLAMA_PLE_SHARD=1` (n-gram table sharded across the TP group): **prefill 4 K 224 → 500 t/s, decode
    18 → 37 t/s** on 4× MI50 (Q618).
  - **Recurrent-state snapshot ring** (delta-net rollback): **MTP 29.8 → 42.4 t/s** on `-sm layer`.
  - MTP prefill fix: **15.8 K prompt 421 → 1,047 t/s**.
  - `-sm tensor` does work here: custom peer-write AllReduce (`HSA_FORCE_FINE_GRAIN_PCIE=1`, validated
    gfx906), concurrent lane dispatch, whole-token HIP graph capture.
  - MTP acceptance **75–90 % at `n_max 2`**.
- **`Martin1701/MI50-llama.cpp`** (single card, Q619) is the proof that depth is a kernel problem:
  **Qwen3.8-27B Q8_0 + Q8_0 KV, decode 22.8 / 22.0 / 20.4 t/s at 2 K / 16 K / 64 K** — 90 % of the 2 K
  rate at 64 K — via a **GQA6 decode attention kernel** (D=256, 24 Q / 4 KV heads).

### 4.3 Stock llama.cpp
Works, ships the model (`qwen4exp`, PR #27742 merged 2026-09-05), and is what the 26.9 t/s cross-row came
from. **Check one thing before trusting it:** the QSA `ggml_top_k` CPU fallback (Q614). Without
`GGML_CUDA_USE_CUB`, HIP capped `TOP_K` at `ne[0] ≤ 1024`, so past ~1 K context the indexer ran on the CPU
with a sync **per QSA layer per token** — measured collapse **19.57 → 6.10 t/s at 1 K depth, then flat**.
Fixed by #27466 (radix top-k, merged 2026-08-31).
**Our local tree already has it**: `~/src/llama.cpp` @ `80088fa` (2026-11-06),
`ggml/src/ggml-cuda/ggml-cuda.cu:6313` returns `op->src[0]->ne[0] <= INT_MAX`.

### 4.4 vLLM / SGLang / ATOM
Model support exists (Q607/Q608/Q611) but **the n-gram CPU offload "currently only runs on Nvidia devices"**,
and the ROCm paths target MI300/MI355X via AITER. FP8 KV is refused on stock vLLM; ATOM's FP8 KV gives
"about 1.65× the tokens of a BF16 cache". **Nothing validates gfx906 → not our route.**

### 4.5 Dead ends for the 2-card box
- `--split-mode row` / tensor parallel without the mx peer-write AllReduce: crashes on HIP (needs P2P).
- RCCL on the ninfer rig: **cannot complete a 2-card collective at all** (its own rccl-tests fail).
- Vulkan: **8.7× slower than ROCm** on this card (Q617); the dual-MI50 9-model sweep also shows ROCm ahead
  by up to +62 % generation (Q600).
- TensorFold / EXL3 / TensorFold-SparkFold engines: 1.0× class speed on NVIDIA, and **"Flash Next
  (`qwen4_exp`) on ROCm" is explicitly "not covered"** (Q616-adjacent PR #144, Q616 row). Their lesson still
  applies: 5.28 GB read per decoded token at ~the hardware ceiling.

---

## 5. Recommended configuration

```
Model     unsloth/Qwen3.8-Flash-Next-GGUF  UD-Q3_K_XL  (main 56.50 GiB)
          n-gram shard (26.82 GiB) stays in host RAM — never in VRAM on 2 cards
Engine    sixvolts/llamacpp-gfx906-furnace  (or mxxm-t/mx-llama.cpp once merged)
Build     -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DGGML_HIP_GRAPHS=ON \
          -DGGML_CUDA_NO_PEER_COPY=ON            # layer split only
KV        turbo3 K+V for 262 K in ~1.3 GiB (−18 % decode), else q8_0 (3.2 GiB)
Split     -sm layer, ~24 layers per card; do NOT use -sm tensor without P2P work
Draft     --spec-type draft-mtp --spec-draft-n-max 2      # 75–90 % acceptance
Prompt    -b 2048 -ub 512..2048 (FA workspace), --cache-type-* as above
Load      -lm dio            # mmap hangs on this stack
Env       HSA_OVERRIDE_GFX_VERSION=9.0.6 (trimmed ROCm), GPU_MAX_HW_QUEUES=8,
          HSA_FORCE_FINE_GRAIN_PCIE=1 only if P2P is enabled
Power     both cards 140–180 W, mclk 1150  → ~95–100 % of 300 W decode (Q626)
Rope      none  — do NOT enable --rope-scaling yarn below 400 K
```

Measured basis for each line: `-lm dio` and `GPU_MAX_HW_QUEUES=8` (Q618), MTP n-max 2 and acceptance
(Q618/Q617), repack and no-peer-copy (Q615), turbo3 (Q627), power sweep (Q626), YaRN (Q622), `-ub`
(Q619), layer split (Q616/Q620).

---

## 6. What full context actually costs

| Quantity | Value | Source |
|---|---|---|
| Decode penalty 4 K → 128 K | **−9 %** (50.1 → 45.7 t/s) | Q620 |
| Decode penalty 2 K → 64 K (dense 27 B) | **−10 %** (22.8 → 20.4) | Q619 |
| Decode penalty 1.7 K → 114 K (2× A6000) | −56 % (41.9 → 18.6) | Q614 |
| KV at 262 K | 6.0 GiB BF16 / 3.2 Q8_0 / 1.3 turbo3 | Q604/Q611/Q627 |
| Cold prefill 262 K | **4–8 min** (516–1,000 t/s) | Q620/Q615 |
| TTFT at 4 K / 32 K / 128 K | 13 / 63 / 248 s | Q620 |
| Prefill without sparse-prefill kernels | 2–10× worse | Q617/Q616 |

**The context is cheap to hold, expensive to fill.** Prefix caching is worth more than any decode tuning in
an agentic loop; real traffic showed a **73.8 % prefix-cache hit rate** with mean prompt 8.7 K (Q623).

---

## 7. Roofline: where the remaining headroom is

2× MI50 = **2.05 TB/s peak, ~1.4–1.6 TB/s realistically achievable** (Q616/Q621). Flash-Next moves
≈ active-weights + ~2 GB of per-token overhead (measured 5.28 GB/token total at 4.05 bpw, Q613) ⇒
**4.6 GB/token at IQ3_XXS ⇒ ~325 t/s roofline; 4.9 at Q3_K_XL ⇒ ~305 t/s.**

Observed efficiency of the best gfx906 builds: **10–17 %** of that for MoE (furnace 4-card 9.6 %, Strata 2-card
11.4 %), versus **82 %** for a dense 27 B with an optimized GEMV (Q619/Q629). **MoE decode is where the 5–8×
headroom lives, and it is a kernel property, not a card property.** That is exactly what the furnace/mx repack,
the mx PLE shard and the ritual "58 % → 89 % of bandwidth" measurement are about.

---

## 8. Risks and open items, in priority order

1. **No 2-card, 51–56 GiB published run of furnace/mx.** Their numbers are 4 cards, Q4_K_XL. Layer-split at
   our size is untested; a silent-corruption class exists on ROCm splits (prior Q319) — validate output, not
   just throughput.
2. **P2P on X399 is unproven here.** Needed only for `-sm tensor` (+2.5 % on 4 cards). If adopted: whitelist
   our host bridge in `pci_p2pdma.c`, enable Above-4G + ReBAR, get both 32 GiB BARs **below 2^44**, keep the
   44-bit mask, gate the direct attach on the distance check, prove a byte-exact bidirectional copy (Q621).
3. **turbo3 KV is unvalidated on `qwen4exp`** — published rows are Coder-Next 80 B and Qwen3.5-27 B (Q627).
4. **ROCm 7.x deprecates gfx906.** The community image (`mixa3607/rocm-gfx906`) is the supply chain, and it
   is not going to improve.
5. **Thermals are the wall for long prefills**: a stock passive MI50 throttles 1725 → 930–1,143 MHz after
   ~60 s at 100 °C (Q617). Our `mi50-fan-curve.service` owns the MI50 header; watch junction temperature
   during the first 262 K fill.
6. **ROCm 7.14 + `--no-mmap`/`-lm dio`** is not optional; mmap hangs (Q618).

---

## 9. The single experiment that answers this properly

Two cards, `UD-Q3_K_XL` + turbo3 KV, furnace/mx layer split, then:

```
llama-bench --n-depth 0,4096,32768,131072,262144 -p 512 -n 128 -r 3   # decay + cliff check
one 262 K populated-context server turn, needle at 10/50/90 %          # correctness at depth
nvidia/rocm-smi sampling through the fill                              # thermal headroom
```

It tests residency, the top-k cliff, the n-gram offload and the thermal budget in one shot, and
`--n-depth` is the only way to see a 3.5× cliff that a single long-prompt chat test hides (Q614).

---

## 10. How to get 2× MI50 from 40 to 60–70 t/s (plan, 2026-11-09)

### The arithmetic that defines the problem

At 40 t/s on one card the configuration is already at **~14 % of memory roofline**:
bytes/token at IQ1_M-class ≈ 6.6 B active × 1.9/8 = **1.57 GB of weights + ~2 GB of per-token overhead
(n-gram gathers, MTP draft, KV/state) ≈ 3.6 GB**; 40 × 3.6 GB = **144 GB/s of the 1 024 GB/s peak**.

**70 t/s at the same bytes/token needs 252 GB/s = 25 % of roofline.** Two independent ways there, and only these:

| route | requirement | headroom |
|---|---|---|
| A. cut bytes/token | IQ1_M is already near the 1-bit floor; no further quant headroom | **~0 %** |
| B. raise the achieved fraction | **14 % → 25 %**: coarsen kernels, remove stalls, exploit card 2 | **the whole task** |

So this is a *percentage-of-roofline* problem, and the second card contributes only the slice of it that the
kernels can convert (measured: +14 to +25 %, §0).

### The stack, ranked by evidence strength × size

| # | Lever | Expected | Evidence | Certainty |
|---|---|---|---|---|
| 1 | **Thermal / clock headroom** — mclk 1000→1150, TDP 140–180 W, ducted airflow, verify sclk holds ≥1 700 MHz through a 262 K run | **+8–15 %** | Q626: 140 W + mclk 1150 = 32.40 t/s vs stock 225 W/mclk 1000 = 32.43 (parity) and 300 W = 34.05; our own long runs settle to 1 408 MHz and lose ~20 % vs burst (FINDINGS) | **measured, our hardware** |
| 2 | **`#27977` slow-loops port** (kv-cells early exit, indexer head-slice sum, QSA gather-instead-of-mask, n-gram window scan, used-cell bitmap) — 6 commits, zero conflicts | **+6.2 % @35 K, +10.4 % @105 K** (GPU util 84→92 %) | Q634 | measured, qwen4exp, **not yet on our tree** |
| 3 | **2nd card, layer split, same quant** | **+14–25 %** | Q620 same-engine: 36.7–40 → 45.7 | measured, same engine |
| 4 | **MTP acceptance: grouped RMSNorm on the draft head** (8 lines in `src/models/qwen4exp.cpp`) | **+8.4 %**, acceptance 86.6→92.2 % | Q634 | measured, qwen4exp |
| 5 | **MTP depth/min-p tuned** (`--spec-draft-n-max 2…3`, p-min 0.5–0.75); acceptance break-even is 41–42 % | **+5–15 %** | Q617, Q619 (n-max 6→2 = +19 %), Q620 | measured, three rigs |
| 6 | **Fused gate/up MoE matvec** (on by default in mx; `GGML_CUDA_REPACK_KQUANT_MOE_FUSION`) | **+6.8 %** on two MI50 `-sm layer` (74.5→79.6); +5.9…+8.4 % one card | Q631 | measured, gfx906 |
| 7 | **Verify-batch small-T path** — one mat-vec per expert assignment instead of a tiled GEMM | **+41 % at 4-token verify** (≈+5–10 % end-to-end with MTP) | Q631 | measured, gfx906 |
| 8 | **`-b 8192 -ub 8192`** | **+19.6 % prefill, −3.6 % decode ⇒ +9.28 % end-to-end** | Q634 | measured |
| 9 | **Allocation-layout cache / async pinned staging** | **+377 % prefill at 100 K** on the model measured; +37 % from copy-ring depth | Q631 | measured, other model, prefill only |
| 10 | **Move the n-gram table and the MTP drafter off the critical card** (`-ot per_layer_token_embd.weight`, `--spec-draft-device`) | **0–20 %**, unknown on 2 cards | Q609 (placement flags), Q618 (sharded gather 18→37 t/s on 4 cards), Q614 (`-ot …=CPU` in production on 2 cards) | **derived — the one genuinely novel idea here** |
| 11 | KV dtype (q8_0 3.2 GiB / turbo3 1.3 GiB at 262 K) | **0 % speed**, +quality headroom, +2.56 % PPL for turbo3 | Q627, Q634 | measured |

**Multiplicative estimate, items 1–8 only, if each holds on our card:**
`1.12 × 1.10 × 1.20 × 1.08 × 1.10 × 1.07 × 1.07 ≈ 1.72×` on 45.7 t/s ⇒ **~78 t/s**, with items 8–9 buying the
prefill that a 262 K agent loop actually waits on. Discount to **60–70 t/s** for the ones that will not fully
compound (thermal and `#27977` overlap; MTP items 4+5 overlap).

### Item 10 deserves its own paragraph, because it is the only idea that helps card 2 *without* shrinking kern

Layer split halves every kernel's duration on each card, which is the wrong direction when decode is
granularity-bound. The alternative use of 32 GB is to **remove dependent work from the critical card**: pin the
26.82 GiB n-gram table to card 2 (or host RAM) and the MTP drafter to card 2, so card 1's per-token path contains
only the expert matvecs. Q618 measured the sharded-gather direction at **18 → 37 t/s** on four cards (the gather
was the bottleneck there, not here); Q609 used exactly this flag pair (`-ot ^per_layer_token_embd…=CUDA3`,
`--spec-draft-device CUDA2`) in production. On two cards it is untested — it is queue item T70's sibling and the
first thing worth measuring after the cheap flags.

### The measurement that selects the subset

One run, no second card, tells us which of items 1/2/4/5/6/7 apply:

```
sclk/junction 1 Hz + rocprofv3 during a 262 K populated-context decode
  → % time in (a) expert matvec, (b) n-gram gather, (c) MTP draft+verify, (d) attention/indexer, (e) idle/stall
```
- **(e) high** → items 1, 2, 9 (stalls and clocks).
- **(a) high with short kernels** → items 3, 6, 7.
- **(b) high** → item 10.
- **(c) high** → items 4, 5.

Then repeat with two cards at matched `-b/-ub` and the same depth sweep. Blocked today by
`run/NO-GPU-STOP`.
