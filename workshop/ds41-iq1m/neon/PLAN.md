# Neon Plan: DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M on 3× MI50 + RAM Tier

Every number is labeled **MEASURED**, **DERIVED**, or **ESTIMATE**.

## 1. Exact Weight & Memory Budget (DERIVED from `meta/iq1m_allocation.txt` + GGML block geometry)

`meta/budget.py` approximated `IQ1_S` as 1.5 bpw (exact GGML: `50 B / 256 = 1.5625 bpw`) and `IQ2_S` as 2.5 bpw (exact: `82 B / 256 = 2.5625 bpw`). Using exact GGML block bytes over all 1,042 backbone tensors (excluding external Engram FP8 tables):

- **Routed experts** (`40 layers × 384 experts = 15,360`, `[2304, 5120]` gate/up + `[5120, 2304]` down): **106.985 GiB (114.874 GB)** (DERIVED; +3.09 GiB over `budget.py`'s 103.9 GiB). Per expert: **6.912 to 9.861 MB**, mean **7.479 MB** (`7,478,784 B`). Active per token (240 experts): **1,794.91 MB** (DERIVED).
- **Dense backbone** (all non-expert tensors): **5.741 GiB (6.165 GB)** (DERIVED): shardable attn `q_b/o_a/o_b` Q5_K `3.086 GiB`, `shexp` Q5_K `0.906 GiB`, `token_embd` Q5_K `0.424 GiB`, `output` Q5_K `0.424 GiB`, `engram_kv` Q5_K `0.202 GiB`, replicated `q_a/kv` Q8_0 + `router`/indexer/compressor BF16 + HC/norms F32 `0.700 GiB`.
- **Total backbone**: **112.726 GiB (121.039 GB)** (DERIVED; matches `121.04 GB`).
- **1M-token CSA KV cache** (`1,048,576` tokens, 4 `kv_source_layers` `[2,8,14,20]` with ratios `[2,2,2,1]`, `2,621,440` compressed slots): `FP4_E4M3_16` latent (`288 B/slot` = `720 MiB`) + `FP4_E8M0_32` indexer keys (`68 B/slot` = `170 MiB`) + 128-token window (`~5 MiB`) = **0.88 GiB/card** (DERIVED).

### Per-card VRAM budget (3× MI50, usable arena ceiling = **30.2 GiB/card** = 90.6 GiB total, MEASURED/SPEC)

| Component (GiB/card) | TP3 (`3/3/3` perm + `4/2/3` cold) | TP3 (`3/3/3` all) | Hybrid TP3-Dense + EP3-Whole | Layer Split (PP3: 14/12/14) |
|---|---:|---:|---:|---:|
| Dense weights (`token_embd` on CPU) | 2.24 | 2.24 | 2.24 | 1.91 |
| 1M CSA KV + indexer keys | 0.88 | 0.88 | 0.88 | 0.38 (avg) |
| Scratch + code + BAR0 + RAM slots | 0.95 | 0.95 | 1.10 | 0.95 |
| **Non-expert VRAM (raw / DSpark)** | **4.07** | **4.07** | **4.22** | **3.24** |
| **Resident experts (raw, 3 cards)** | **78.39 GiB (73.3%)** | **78.39 GiB (73.3%)** | **77.94 GiB (72.9%)** | **80.88 GiB (75.6%)** |
| **RAM tier (raw)** | **28.60 GiB** (fits `<=30 GiB` TTM pool!) | **28.60 GiB** | **29.05 GiB** | **26.11 GiB** |
| **Resident experts (+8.2 GiB DFly2)** | **70.20 GiB (65.6%)** | **70.20 GiB (65.6%)** | **69.75 GiB (65.2%)** | **72.68 GiB (67.9%)** |
| **RAM tier (+8.2 GiB DFly2)** | **36.79 GiB** (needs registered USERPTR >31.3 GiB TTM) | **36.79 GiB** | **37.24 GiB** | **34.31 GiB** |

Note on `COMMON.md` UPDATE 5 #7 (`ttm pages_limit = 31.3 GiB`): raw decode + 1M KV requires only **28.60 GiB** of RAM experts (fits in a `<=30 GiB` ROCr host pool allocated in `<=2 GiB` blocks). Adding an uncompressed 8.2 GiB DFly2 head pushes RAM to **36.79 GiB**, requiring either registered USERPTR at 38 GiB or a smaller/quantized DFly2 head.

## 2. Parallelism Comparison with RAM-Tier Misses Included

Measured H2D links (`COMMON.md` UPDATE 3, **MEASURED**): Rank 0 (x16) **14.06 GB/s**, Rank 1 (x8) **7.16 GB/s**, Rank 2 (x16) **14.07 GB/s**, joint **35.29 GB/s** (no mutual slowdown).
Measured empty launch: **1.27 us** (qwen4 UPDATE 32, **MEASURED**); ~540 launches/tok (**DERIVED** from live DS4.1 raw plan `543–559` launches = `~0.85 ms`).
BAR0 AllReduce: **80 exchanges/tok** (2/layer × 40 layers, `~15 us` each = `~1.20 ms`, **ESTIMATE** from measured 12.98/6.85 GB/s peer links) for TP3/EP3 vs **2 hops/tok** (`~0.05 ms`) for Layer Split.

Because `inter = 2304 = 9 × 256` (exact multiple of the 256-element superblock of all five IQ types), we compare four expert splits using exact `Binomial(6, p)` per-layer miss distributions and `60 us/layer` SDMA overlap behind `shexp` + resident experts (all times **DERIVED**):

| Split design | PCIe time for `m=1 / 2 / 3` misses (us) | GPU base (ms) | Raw `78.4 GiB` VRAM (`28.6 GiB` RAM): rand `26.7%` / 2× `13.4%` / 4× `6.7%` | `70.2 GiB` VRAM (+DFly2): rand `34.4%` / 2× `17.2%` / 4× `8.6%` |
|---|---:|---:|---:|---:|
| **TP3 `3/3/3` perm + alt `4/2/3 & 3/2/4` cold (CHOSEN)** | **236 / 464 / 696** | **9.07** | **21.98 / 15.19 / 12.02 ms** (**45.5 / 65.8 / 83.2 tok/s**) | **26.06 / 17.09 / 12.91 ms** (**38.4 / 58.5 / 77.4 tok/s**) |
| TP3 symmetric `3/3/3` (`768/768/768`) | 348 / 696 / 1045 | 9.07 | 29.37 / 18.85 / 13.84 ms (34.1 / 53.1 / 72.3 tok/s) | 35.59 / 21.81 / 15.25 ms (28.1 / 45.9 / 65.6 tok/s) |
| Hybrid TP3-Dense + EP3-Whole (`any_rank`) | 532 / 532 / 1045 | 9.71 | 29.75 / 21.31 / 16.22 ms (33.6 / 46.9 / 61.7 tok/s) | 34.18 / 23.89 / 17.79 ms (29.3 / 41.9 / 56.2 tok/s) |
| Layer Split (PP3: 14/12/14 layers) | 686 / 1371 / 2057 | 18.33 | 60.26 / 38.93 / 28.51 ms (16.6 / 25.7 / 35.1 tok/s) | 72.69 / 44.99 / 31.47 ms (13.8 / 22.2 / 31.8 tok/s) |

- **Why Layer Split loses (2.6–2.8× slower)**: Only 1 card executes at a time during raw decode → 1× HBM2 (`18.33 ms` vs `9.07 ms`) AND 1 PCIe link at a time for demand misses (`10.2–14.06 GB/s` vs `35.29 GB/s`); the 2.5 GiB saved VRAM cannot offset losing 2/3 of HBM and 2/3 of PCIe.
- **Why EP3-Whole loses at realistic miss rates (1.25–1.35× slower)**: At 7–17% miss rate (`0.4–1.0` misses/layer), most miss-layers have `m = 1` miss, which cannot stripe across links (`532 us` on one x16 link vs `236 us` striped 4:2:3!).
- **Why Symmetric TP3 `3/3/3` loses (1.20–1.35× slower)**: Every miss sends `1/3` over the x8 card (`7.16 GB/s`), capping effective aggregate H2D at `3 × 7.16 = 21.48 GB/s`.

## 3. Chosen Design & Iron Rule Check

- **Chosen design**: **TP3 (`3/3/3` permanent resident experts in VRAM + alternating `4/2/3` and `3/2/4` cold experts in RAM)**, matching Astra's proposal (`astra/work/NOTES.md` UPDATE 3):
  - **Dense / Attention / Shared Experts / Head**: TP3 (reuse existing live DS4.1 attention, CSA 1M KV, indexer, compressor, HC, Engram FP8, BAR0 AllReduce, prefix cache, server). `attn_q_b/o_a/o_b` sharded (24/16/24 group-aligned optional for x8 relief), `token_embd` on CPU.
  - **Resident routed experts (`3/3/3` = `768 / 768 / 768` inter)**: perfectly balanced VRAM (`~26.1 GiB/card` raw, `~23.4 GiB/card` +DFly2) and balanced HBM2 compute across all 3 cards.
  - **RAM-tier routed experts (`4/2/3` for even expert IDs = `1024 / 512 / 768`, `3/2/4` for odd = `768 / 512 / 1024`)**: every width is an exact multiple of 256 (`2/3/4 × 256` IQ blocks, zero padding), matching the `14.06 : 7.16 : 14.07` (`39.8% : 20.3% : 39.9%`) measured H2D ratio (`38.9% : 22.2% : 38.9%` average → **~32.2 GB/s** effective!).
  - **RAM-tier interface**: `core/offload/ram_tier.hpp` with `Key{layer, expert, rank}`, `rank == shard`; resident shards registered with `rank = r`, cold shards with `rank = any_rank` and fetched with `required_rank = r`.
- **Iron Rule proof**: Stored in `proofs/split_tp3_alt423/{proof.json,PROOF.md}` (runs `offload` and `what-if` on `ds41_giga_fitq_tp3` scaled openly to IQ1_M's `1,794.91 MB/tok`, verified by `gate/merge_gate.py`).

## 4. What Would Refute This Design

1. **Per-transfer SDMA overhead > 100 us**: `TP3-alt423` launches 3 parallel SDMA copies per miss vs 1 in `EP3-whole`; if submission + fence latency exceeds ~100 us, `EP3-whole` wins for `m >= 2`.
2. **Concurrent shader + SDMA H2D contention**: UPDATE 3 measured 35.29 GB/s with no concurrent shaders or BAR0 traffic; if simultaneous GPU HBM2 + BAR0 AR cuts joint H2D below ~15 GB/s, CPU AVX2 MoE compute on misses (46.3 GB/s DDR4, Iron Rule `cpu_moe` / `hybrid`) could beat PCIe streaming.
3. **Asymmetric `4/2/3` kernel latency regression**: If running `1024`-wide cold shards on one x16 card while the other runs `768`-wide stalls longer than saved PCIe time (e.g., IQ kernel HBM efficiency < 150 GB/s), `4/2/3` loses to `3/3/3` when miss rate < 5%.
4. **Card-measured step time > 20% above forecast** (after first measured baseline on `ds41_iq1m_tp3`): correct the model before optimizing kernels.
