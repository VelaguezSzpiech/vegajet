# DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder IQ2_XXS: placement and decode model (2026-11-12, 80346f)

**Status:** analysis only, CPU only. No GPU work, no downloads, nothing loaded. **No number here was measured on this model.**
Labels:
- **EXACT**: read from shard 1's GGUF metadata (`.ok` present) or the llama.cpp `deepseek41` source (`~/src/llama.cpp` @ `80088fa`).
- **DERIVED**: arithmetic on EXACT inputs plus published file sizes.
- **MEAS**: measured on this box for a different model, with its source.
- **E**: external.
- **ASSUMED**: an unverifiable input.
- **INFERENCE**: a prediction.

GB = 10⁹ B, GiB = 2³⁰ B.

**Input limits:**
- Shard 1 has `tensor_count 0`. The per-tensor table lives in shards 2–5, which are still downloading and were not read.
- The tensor **shapes** are EXACT. The parameter count rebuilt from llama.cpp's `load_arch_tensors` gives **280.05 B**, against the publisher's 280.1 B. The tensor count rebuilt the same way gives **1043**, against `split.tensors.count` = 1043.
- The per-tensor **types** are unknown. Bytes are therefore split into two average rates, routed experts and everything else (dense). They are solved from two published totals: Coder 72,123,567,456 B, and the unpruned IQ2_XXS build at 138.2 GB.
- `kept-experts.json` holds expert ids only, **no routing statistics**.
- **Re-check when shard 2 has its `.ok`:** dump the tensor table with gguf-py, as in §7.

## 1. Architecture (EXACT, `deepseek41`)

| Item | Value |
|---|---|
| Layers | 40 (`compress_ratios` has 43 entries; there is no MTP graph, because DSpark is a separate GGUF) |
| Hidden size | 5120 |
| Hyper-connections | ×4: the residual stream is 4×5120 |
| Vocabulary | 129,280 |
| Attention | MLA-like: 64 query heads, **1 KV head**, latent K = V = 512, q_lora 1280, output LoRA 1024 × 8 groups, SWA window 128 |
| Compressed KV layers | 0–1: SWA only. 2–19: CSA, ratio 2. 20–39: HCA, ratio 1 |
| Cross-layer KV sharing | Only layers **2, 8, 14** (CSA) and **20** (HCA) own compressed rows. Each row is 512 KV + 128 index-K = 640 elements |
| Lightning indexer | 32 heads × 128, top-k **512**. Index source layers are 2, 8, 14, 20, 24, 28, 32 and 36. Candidate pre-selection from layer 20 keeps 2048 blocks × 8 = 16,384 positions |
| Routed experts | **192 kept** of 384, **6 active**; FFN 2304. One expert = 3×5120×2304 = **35,389,440 params** |
| Shared experts | 1 per layer, same shape |
| Engram | Layers 1 and 14, each with 3 n-gram orders × 8 heads = 24 rows of 256 dims. **48 rows per token** |
| Engram table size | 768,022,850 rows × 144 B (IQ4_NL) = 110,595,290,400 B, plus a 416 B header: the file size exactly |

## 2. Byte budget

### 2a. Totals

| Block | Params | Bytes | GiB | Basis |
|---|---:|---:|---:|---|
| Routed experts, 40 × 192 | 271.79 B | **66.08 GB** | **61.54** | DERIVED: 1.945 bpw average (a mix of IQ1_M, IQ2_XXS and IQ2_XS, E Q264) |
| One expert | 35.39 M | **8.604 MB** | 0.0080 | DERIVED |
| Experts of one layer (192) | 6.79 B | **1.652 GB** | 1.539 | DERIVED |
| One expert slot in every layer (×40) | 1.416 B | **344.2 MB** | 0.321 | DERIVED: this is the unit of "trimming" |
| Dense, total | 8.26 B | **6.04 GB** | **5.62** | DERIVED: 5.85 bpw average (README: "dense held at higher precision") |
| … attention (wq_a/b, wkv, wo_a/b) | 5.065 B | 3.70 GB | 3.45 | Shapes EXACT; bytes ASSUMED at the 5.85 bpw average |
| … shared experts | 1.416 B | 1.03 GB | 0.96 | Same |
| … router, hyper-connections, compressor, indexer, norms | 0.141 B | 0.10 GB | 0.10 | Same |
| … `engram_kv` projection (layers 1, 14) | 0.315 B | 0.23 GB | 0.21 | Same |
| … `token_embd` (row lookup, can stay in host RAM) | 0.662 B | 0.48 GB | 0.45 | Same |
| … `output` head | 0.662 B | 0.48 GB | 0.45 | Same |
| **Transformer file, total** | 280.05 B | **72.12 GB** | **67.17** | EXACT (published sizes) |
| **Must sit on GPU for an all-GPU decode** (everything except `token_embd`) | | 71.64 GB | **66.71** | DERIVED |
| Engram table | 196.6 B | 110.60 GB | 103.00 | EXACT |

**Uncertainty:**
- The 138.2 GB published total is rounded to ±0.05 GB, which moves expert or dense bytes by about ±0.05 GB.
- If the router (`ffn_gate_inp`) is F32, the expert total falls by about 0.08 GB and the dense total rises by the same.
- The per-tensor split inside the dense block is ASSUMED uniform until shard headers can be read.

### 2b. Per layer (average)

| Item | Per layer |
|---|---:|
| Dense (attention, shared expert, small tensors) | ≈121 MB (ASSUMED uniform bpw) |
| Routed experts | 1,652 MB |
| Extra on layers 1 and 14 | +115 MB each (`engram_kv`) |
| Extra on the last layer's card | +483 MB (`output`) |

### 2c. Bytes read per decode token

| Item | Value |
|---|---:|
| Dense (excluding embeddings) | **5.552 GB**, 73 % of weight traffic |
| Routed experts (6 × 40 × 8.604 MB) | **2.065 GB**, 27 % |
| **Weights, total** | **7.617 GB**, 16.09 B active params (the publisher states "16 B active") |

**Key fact: dense traffic dominates.** Expert placement touches only 27 % of the bytes read each token. Only a layout that runs the **dense** work in parallel, or moves it to a faster device, changes the main term.

### 2d. KV cache

DERIVED from `llama-kv-cache-dsv4.cpp:1276-1415`. All layers are K-only. Per token the cache stores 3 CSA rows × 640 / 2 plus 1 HCA row × 640 = **1,600 elements**.

| Context | KV at f16 (3,200 B/token) | KV at q8_0 (1,700 B/token) | KV + indexer read per decode token (f16) |
|---|---:|---:|---:|
| 4 K | 12.5 MiB | 6.6 MiB | 32 MB |
| 64 K | 200 MiB | 106 MiB | 84 MB |
| 128 K | 400 MiB | 212 MiB | 126 MB |
| 1 M | 3.2 GiB | 1.7 GiB | 713 MB |

How the read column is built:
- The indexer reads 640·D + 1024·min(D, 16384) B.
- Top-512 gathers read 38 × 512 × 512 × 2 B = 19.9 MB.
- The SWA window reads 5.2 MB.
- The raw SWA cache adds about 26 MiB fixed, ASSUMED with a ubatch of 512.

**Layer-split rule:** put the cut at the **layer-20 boundary**. Then no device needs a mirror of another device's KV source (`comp_read` mirror logic). Any other cut adds one source's rows on the second card.

**Consequence:** at 128 K, depth adds 1.7 % of the weight bytes. Decode for this architecture is **nearly flat with depth**, unlike Flash-Next, whose measured depth term is 63 ns per token of context (roofline §1b).

### 2e. Other budget items

| Item | Value | Basis |
|---|---|---|
| Compute buffer | **1.25 GiB per MI50**, 0.8 GiB on the 3070 | ASSUMED: logits are 129,280 × ubatch × 4 B = 0.26 GB at ubatch 512, plus 4× hyper-connection activations |
| Runtime | 0.47 GiB per MI50 at idle | MEAS: a74857 handoff §2 |
| Display on the 3070 | ≈1.0 GiB | Given by the user |
| CUDA context | ≈0.3 GiB | ASSUMED |
| **Weight capacity per MI50 at 64 K** | 32 − 0.47 − 1.25 − 0.2 = **30.08 GiB** | Both cards together: **60.16 GiB** |
| **Weight capacity of the 3070** | 8 − 1.0 − 0.3 − 0.8 = **5.9 GiB** | Leaves 0 GiB for KV, which must then live on an MI50 |

**Overflow on 2× MI50:** 66.71 − 60.16 = **6.55 GiB = 7.04 GB = 20.4 expert slots per layer (10.6 % of the experts)**.

### 2f. Engram

| Item | Value |
|---|---|
| Lookup per token | **48 rows × 144 B = 6,912 B**, about 48 random 4 KiB reads |
| Load at 20 t/s | ≈ 1 k IOPS, trivial for the BC511 |
| Exposed latency | ≈ 0.35 ms per token. Layer 1's 24 rows are read right after sampling; MEAS Strata direct read reaches 72,630 rows/s (roofline §9). Layer 14's rows can be prefetched during layers 1–13 |
| RAM | Cannot hold the table (103 GiB). Page cache absorbs repeated n-grams |
| Verdict | **Never the bottleneck** |

## 3. Speed model and inputs

The model is INFERENCE. Per token, it adds three costs:
- GPU bytes divided by the GPU's effective rate (R);
- CPU expert time;
- host-staged hops, plus KV, Engram and one layer-split hop (0.6–1.0 ms).

| Input | Value | Label |
|---|---|---|
| R, llama.cpp class | **61.6 GB/s**: Flash-Next Q2_0 decode, compute-bound (gfx_act 99 %, umc 12 %) | MEAS, run `20261109T1309Z-a74857-iso-d0-long` |
| R, Strata class | **135 GB/s**: middle of the 112–158 GB/s weight-stream band of the Coder IQ1_M | MEAS, roofline §6 |
| R, hardware ceiling | **729 GB/s** = 80 % of the measured 911 GB/s peak | MEAS, bwm2 |
| Cross-check for R | 16.09 B params at the llama.cpp-class 145 Gparam/s gives 111 ms per token, close to the byte model's 124 ms | INFERENCE |
| 3070 effective rate | 250 / 300 / 358 GB/s for the three classes (56 / 67 / 80 % of 448) | **ASSUMED**, unmeasured on this box |
| CPU expert | 70.8 MFLOP at **55 GFLOPS** = **1.29 ms per expert-token**, compute-bound (RAM side 0.14 ms at 63 GB/s) | MEAS-derived for Ornith IQ3_XXS (`ornith-agentic-speed-plan` §), ASSUMED to transfer to IQ2_XXS |
| PCIe | x16: 14.2 GB/s H2D, MEAS. x8 card: 7.1 GB/s, **ASSUMED** | |
| Host-staged small hop | **40 µs**: P2P is blocked (IOMMU translated) and CUDA↔HIP has no peer path | **ASSUMED** |
| Routing mass on the coldest 10.6 % of experts | **10.6 %** if uniform (pessimistic); **4 %** if skewed and placed least-frequently-used | Skewed value ASSUMED. E Q272: 23.6 of 132 GB on card still gave 16.7 t/s, which is impossible over 14 GB/s PCIe unless the hit rate is far above the capacity fraction |
| External anchor | 1 MI50 + 62 GB, unpruned IQ2_XXS, Strata private patches: 16.7 t/s plain, 19.6 with `--experts 5`, **23.0 with DSpark** at 7.5 K | E, Q272/Q413 |

## 4. Placements: predicted decode t/s at 64 K

Values at 4 K and 128 K are within ±0.4 t/s of the 64 K value.

| | Layout | llama.cpp class (61.6 GB/s) | Strata class (135 GB/s) | HW ceiling (729 GB/s) | Binding link |
|---|---|---:|---:|---:|---|
| a | Layer split at layer 20; 6.55 GiB overflow on **CPU**; uniform / skewed routing | 6.4 / 7.3 | **11.1 / 14.2** | 22 / 40 | MI50 dequant issue rate; the CPU (55 GFLOPS) is the second term, adding 33 / 12 ms per token |
| a2 | Same, but overflow **streamed over PCIe** (x16 + x8) and computed on GPU (Strata-style LRU) | 7.4 / 7.8 | 14.8 / 16.4 | 46 / 66 | MI50 issue rate, then PCIe: 219 / 83 MB per token at 21.3 GB/s |
| b | Layer split; **3070 holds ≈ 4 whole layers of experts** (5.9 GiB); 0.4 GiB residual on CPU, or cut | 8.1 (8.2 cut) | **17.0 (17.6 cut)** | 72 (84 cut) | MI50 issue rate; 3070 hops are only 8 × 40 µs |
| c | Dense and attention on MI50-A; experts **expert-parallel** over A and B; CPU overflow | 6.9 / 7.9 | 11.5 / 14.9 | 21 / 37 | Dense stays serial on A, plus 80 hops (3.2 ms) to the x8 card; gains only on the 27 % expert term |
| d | **Tensor-parallel** 2× MI50; η = 1.5 / 1.8 / 2.0 by class; ≈0.6 GiB replicated, so 7.1 GiB overflow | 8.2 / 9.9 | 13.9 / 19.8 | 22 / 40 | CPU overflow; then the issue rate ÷ η; 80 allreduces at 40 µs |
| d-fit | TP with **every** weight on the cards: needs the cut in (e) | 11.6 | **28.3** | **108** | Issue rate ÷ η, then allreduce latency (3.2 ms is 35 % of the time at the ceiling) |
| e | **Trim to fit**: 21 slots per layer removed (192 → 171, −7.2 GB), layer split, all GPU | 8.0 | **17.5** | 89 | MI50 issue rate only |
| f | **Dense, attention and output on the 3070** (5.17 GiB) + experts expert-parallel over both MI50s (30.8 GiB each) | 22.4 | **32.3** | 47 | The 3070 dense stream (5.55 GB/token); 80 cross-vendor hops (3.2 ms) |

**Layout (f) is the realistic winner** because it moves the 73 % dense term onto the 3070. A CUDA GPU at even 250–300 GB/s effective (ASSUMED) beats an issue-bound MI50 at 62–135 GB/s.

Caveats for (f):
- **It is tight.** Each MI50 needs about 31.54 GiB of its 32 GiB (0.46 GiB slack). The 3070 needs about 7.5 GiB of 8 GiB including the display; moving `output` (0.45 GiB) to an MI50 helps.
- **Every input is unverified:**
  - the 3070's throughput on these dense types;
  - cross-vendor hop latency;
  - a single engine that can drive CUDA and HIP together. Strata cannot (Q222). llama.cpp `GGML_BACKEND_DL` with both backends is **ASSUMED** possible and is unverified for `deepseek41`.
- **No gfx906 engine for `deepseek41` is proven here.** The public Strata dsv41 has no gfx906 port (Q409/Q412–Q414); the local llama.cpp tree has the architecture but is untested on this card.
- **DSpark is excluded.** E: ×1.17 on the anchor rig. It costs about 8 GiB more weights, which this layout cannot fit.

**Ranking under the Strata class (INFERENCE):**
1. (f), 32 t/s
2. (d-fit), 28 t/s: needs a trim plus a gfx906 TP engine
3. (b) or (e), 17–18 t/s
4. (a2), 15–16 t/s
5. (a) or (c), 11–15 t/s

The anchor's 16.7 t/s (unpruned, one card) sits between (a) and (e). That is consistent with the 112–158 GB/s band, since its 5.55 GB of dense in about 60 ms implies at least 93 GB/s.

## 5. What "cut ~3 GB" and "cut ~10 GB" buy

| | Cut ~3 GB | Cut ~10 GB |
|---|---|---|
| Expert slots removed per layer | **9** (192 → 183): 3.10 GB / 2.88 GiB | **29** (192 → 163): 9.98 GB / 9.30 GiB |
| Share of remaining experts | 4.7 % | 15.1 % |
| Overflow on 2× MI50 (6.55 GiB today) | 3.67 GiB: the CPU tier halves | **None**, 2.75 GiB spare. All-GPU; almost enough for 1 M f16 KV (3.2 GiB); DSpark (about 8 GiB) still does not fit |
| Layout (a), Strata class, uniform routing | 11.1 → ≈13.6 t/s | → **17.5 t/s** (= layout e) |
| Layout (b), 3070 overflow | Removes the CPU residual entirely: **17.6 t/s** | 3070 not needed for capacity |
| Layout (d), TP | 7.1 → 4.2 GiB still on CPU: ≈17 t/s | **Fits: 28 t/s (d-fit)** |
| Layout (f), 3070 dense | MI50 slack 0.46 → **1.9 GiB per card**: turns "might OOM" into "fits" | Slack 5.1 GiB per card; KV and buffers no longer a concern |
| Bytes moved per token | Unchanged: 6 experts are still active | Unchanged |
| Quality cost | **Unknown.** The publisher's 384 → 192 cost 5.2 % relative on SWE-bench Verified (81.2 → 77.0) | Same; must be measured |

Selecting which experts to drop:
- **It needs routing frequencies**, which the JSON does not contain.
- **Option 1, a CPU-only calibration pass:** count router hits with llama.cpp eval-callback. The model is mmapped from NVMe, since 72 GB exceeds RAM, so the pass is slow but GPU-free.
- **Option 2:** rerun RCO with per-layer budget 183 or 163.
- **The format forces the same count in every layer.**

**Alternative to dropping experts: ISTA's unpruned IQ1_M ladder sliced with the same kept list.**
- Expert bytes: about 120.7 − 6.1 = 114.6 GB unpruned, ≈ **57.3 GB pruned**, i.e. **−8.8 GB, no experts removed**. This is INFERENCE, and ASSUMES the IQ1_M build's dense types match IQ2_XXS's.
- It fits 2× MI50 with about 1.6 GiB spare and reads 1.79 GB of experts per token instead of 2.07.
- It needs a 120.7 GB download plus a GGUF slicing script, and quality is unmeasured.

## 6. Ceiling and bottleneck per layout

Ceiling of this hardware for this model, single stream, no speculation (INFERENCE):
- Every weight on the two MI50s, tensor-parallel at η = 2, at 729 GB/s per card: 7.62 GB / 1,458 GB/s = 5.2 ms of streaming.
- Plus 80 allreduces: 3.2 ms with host staging, ~1 ms with P2P (P2P needs `iommu=pt`).
- Plus about 0.8 ms of KV and Engram.
- **≈ 108 t/s with host staging; ≈ 140 t/s with P2P.**
- Layer split at the same bandwidth: **≈ 89 t/s**.
- The best layout using the 3070 is capped by the 3070: 5.55 GB / 358 GB/s = 15.5 ms, so **≈ 47–55 t/s**.
- Prediction at today's efficiency: **≈ 30 t/s, layout (f)**.

**The binding constraint today is not a link.** It is the MI50's dequant instruction issue rate (MEAS: 100 % compute busy at 6–12 % HBM). In order:
1. **MI50 issue rate**: binds every layout. 8–20× headroom to the bandwidth roofline.
2. **CPU expert compute**: binds (a) and (c) whenever any routing mass lands on the CPU. Each 1 % of routing mass on the CPU costs 3.1 ms per token.
3. **PCIe**:
   - Binds (a2) through streamed misses.
   - Binds (c) and (d) through latency, not bandwidth: 80 small hops per token, with the x8 link and no P2P.
   - The x8 card matters only for streaming. Layer-split traffic is one 80 KB hop per token.
4. **3070**: binds (f) through its dense stream and its VRAM, which is shared with the display.
5. **Not bottlenecks:**
   - KV and depth: 1.7 % at 128 K;
   - Engram NVMe: about 0.35 ms;
   - host RAM bandwidth: the CPU tier is compute-bound by 9×;
   - power: MEAS no difference between 100 W and 225 W.

## 7. Verify next (no GPU needed for the first two)

1. When shard 2 has its `.ok`, dump the real tensor table:
   `PYTHONPATH=$HOME/src/llama.cpp/gguf-py <venv-with-numpy>/python -c "from gguf import GGUFReader; ..."`.
   The venv at `~/src/local-model-autotuning/venv` has numpy; system python3 does not.
   Replace the ASSUMED uniform dense bpw with real types.
2. Run a CPU-only router-frequency pass, which turns the uniform / skewed bracket in §4 into one number and selects trim candidates.
3. Run a first GPU probe, when one is approved: measure the 3070's dense matvec rate on the real dense types, and the latency of a host-staged HIP↔CUDA hop. These are the two ASSUMED inputs that decide (f) versus (e) or (d).
