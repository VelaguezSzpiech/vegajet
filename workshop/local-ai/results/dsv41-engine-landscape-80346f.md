# DeepSeek-V4.1-Flash custom-engine landscape for 2× MI50 + RTX 3070 (2026-11-12, session 80346f)

Status: **REFERENCE / research only.** Nothing here was built, loaded or measured on this machine. Labels:
**EXTERNAL** = someone else's rig (URL + rig), **INFERENCE** = arithmetic stated, **LEAD** = unverified claim.
New research ids: Q1200–Q1242 in `results/research-log-mi50.md`. Builds on Q273, Q301, Q406–Q414, Q600–Q634, the
3× MI50 plan (`results/DEEPSEEK-V4.1-3xMI50-PLAN.md`) and `results/model-pick-2xmi50-80346f.md`.

Target workload: one user, agentic coding, long context, **40–50 t/s decode**, on 2× MI50 32 GB (gfx906) +
RTX 3070 8 GB + 1920X + 62 GiB DDR4 + NVMe. The model is the ISTA **GSQ-RCO Coder IQ2_XXS** pack (192/384
experts) being fetched by 80346f (`STATUS.md`). The full 384-expert model cannot be made VRAM-resident here.

## 0. What the architecture means for an engine (primary source: config.json + tech report, Q1206)

Numbers from `deepseek-ai/DeepSeek-V4.1-Flash` `config.json` and `DeepSeek_V41_Tech_Report.pdf` §2–3:

| Fact | Value | Engine consequence (INFERENCE unless marked) |
|---|---|---|
| Layers | 40 = 20-layer causal encoder + 20-layer decoder (CED). Decoder global KV is projected from the encoder's last hidden state | **Prefill runs only the 20 encoder layers** plus the decoder KV projections, and a 128-token decoder SWA tail ("bounded replay"). That is the 8B-active prefill vs 16B-active decode |
| Hidden / experts | hidden 5120, `moe_intermediate_size` 2304, 384 routed + 1 shared, top-6, `sqrtsoftplus`, `noaux_tc` | One expert = 3×5120×2304 = 35.4 M params. Routed active per token = 6×40×35.4 M = **8.5 B**; at IQ2_XXS (2.06 bpw) **≈2.06–2.19 GB/token** |
| Attention | 64 query heads, **1 KV head, head_dim 512** (MQA latent), q_lora 1280, grouped low-rank output (8 groups, rank 1024) | ≈130 M attention params/layer → **≈5.2 B dense attention + 1.4 B shared expert + 0.66 B head ≈ 7.3 B dense params read every decode token** |
| CSA2 sparse attention | KV source layers {2,8,14,20}; index layers {2,8,14,20,24,28,32,36}, indexer 32 heads×128, top-512; candidate pool from layer 20: 2048 blocks × 8 = 16,384 | Per token, only the encoder index layers and layer 20 scan the whole context. At 262 K that is ≈45 MB of FP4 indexer keys + ≈5 MB of selected KV: **<1 % of weight bytes, so decode should be nearly flat with depth**. EXTERNAL check: dsx on MI325X gives 114 t/s at 4 K and 110 at 256 K (Q1220) |
| KV | 890 B/token global (FP4 E2M1, E4M3 scale per 16 channels) + per-layer SWA window 128 | 262 K ctx ≈ **233 MB**. Prefix KV can be persisted per session to RAM/NVMe for almost nothing |
| Engram | Layers 1 and 14; N-gram orders {2,3,4} × 8 hash heads × 256 dims; ~16 M-entry prime-sized tables; FP8 in the original | **48 rows per token** (2 modules × 3 orders × 8 heads). At IQ4_NL (144 B/row) that is ≈6.9 KB/token. Addresses depend only on past tokens, so rows can be prefetched |
| DSpark | 3 blocks, SWA 128, block 5, Markov head rank 256, own MoE 128 experts top-3; reads target layers 37–39 | Drafter ≈8 GB at Q8 (Unsloth, Q1227). It is a separate module, so it can live on a different GPU from the trunk |
| mHC | 4 residual streams (`hc_mult` 4), single-pass (shifted coefficients) | Fusing it into one kernel halves activation traffic (tech report §2.4.1). That matters only once weight reads are optimal |
| Released precision | FP8 block 32×32 (ue8m0), **experts FP4**; MXFP4 chosen "to support as many hardware platforms as possible" | gfx906 has no FP4/FP8 math, so every format becomes a LUT/dot4 decode problem |

**Decode byte budget for the Coder pack (INFERENCE).** Dense+shared+attention+head in the pack = 6.08 GB (Q412),
i.e. ≈6.7 bpw average over ≈7.3 B params. Per token: ≈5.5 GB dense (all but the embedding table) + ≈2.1 GB routed
≈ **7.6 GB/token**. The dense part is ~70 % of the bytes. The cards run sequentially under a layer split, so
time ≈ bytes / one card's bandwidth. At 0.75–0.85 TB/s achievable (867 GB/s `dwordx4` microbench, Q1238;
700 GB/s profiling anchor, Q616) that is **9–10 ms → a ~100 t/s bandwidth ceiling**. Consistency check:
4× R9700 (640 GB/s) Coder 59.2 t/s (Q412) is 76 % of its 78 t/s ceiling by the same arithmetic. So **40–50 t/s
needs ~45–50 % of the ceiling with everything resident**. That is plausible for a custom engine and far above
the 15–16 t/s llama.cpp gets on 3× MI50 (Q413).

**Residency on our cards (INFERENCE).** 2 × 32 GiB = 68.7 GB. Subtract dense 6.08 GB (split across the cards, not
duplicated), KV <0.5 GB and ~1.5 GB of buffers per card: **≈59–60 GB is left for experts, against the Coder's
66.04 GB**. About 6–7 GB (~10 %) of experts must go elsewhere: the 3070, RAM with CPU compute, or a lower-bit
cold tier. With a calibration ranking (hottest first), well over 90 % of routed picks should hit VRAM.

## 1. Ranked techniques

Gain = expected decode effect on **our** box for the Coder pack. Effort: S < 1 week, M 1–3 weeks, L > 3 weeks,
for one agent-engineer.

| # | Technique | Expected gain here | Effort | Borrow from (license) |
|---|---|---|---|---|
| 1 | **Fully resident Coder trunk on 2× MI50, layer split, activations-only PCIe hops** | The enabling step: moves from the RAM/NVMe-bound 15–23 t/s class (Q413, Q272) to a ~100 t/s bandwidth ceiling (INFERENCE §0). EXTERNAL anchor: 4× R9700 Coder all-resident 59.2 t/s (Q412). Cross-card traffic is 5120×4 streams×2 B ≈ 40 KB/token, which is negligible on Gen3 x8 | M (with #2/#3) | Strata `strata-dsv41` (MIT; Q412). The gfx906 compat pattern is from our q36 work and `xxDoman/strata-gfx906` (MIT; Q1236, which has **no** DeepSeek support) |
| 2 | **gfx906 IQ2_XXS MoE GEMV: grid table in LDS + `v_dot4_i32_i8` against q8_1 activations, fused gate/up, 4 independent accumulators** | Decides whether #1 reaches the bandwidth roof. IQ2_XXS is ≈3.9 weights/byte; at 0.85 TB/s the ALU budget is ≈3.4 FP32 ops/weight, so the dequant must use dot4. The microbench gives dot4 43–44 TOPS with 4 accumulators vs 22 chained (Q1238). No gfx906 fork has an IQ2_XXS fast path: iacopPBK/turbo do only Q4_0/Q4_1/Q8_0, and the mx repack does no IQ2 (Q1226, Q631). Fused up/gate gave +7 % on other quants (Q631) | M | Upstream llama.cpp `vec_dot_iq2_xxs_q8_1` (MIT) as reference. mx-llama.cpp fused MoE mat-vec (Q618/Q631). ds4fa `v_perm_b32` in-register codebook expansion (MIT, gfx1151; Q1214); `v_perm_b32` exists on GFX9 |
| 3 | **Whole-token HIP graph / persistent decode kernel; no per-block fences** | Decode is ~40 layers × 11–15 kernels (DeepSeek: 11 kernels/layer in decode, Q1206 §3.2) ≈ 450–600 launches. At 5–10 µs each that is **3–6 ms/token, ~30–40 % of a 15 ms budget**. EXTERNAL: dsx runs MI325X decode as one HIP graph; a per-block agent-scope fence cost 80 µs vs 2.2 µs; 8192 vs 2048 waves cost 0.5 ms/token (Q1220) | S–M | dsx AMD runner (MIT; Q1220) |
| 4 | **Re-quantize the dense trunk (attention q_b/o projections ≈4.7 B params, shared expert) from ≈6.7 bpw to ~4.5 bpw (Q4_K/IQ4_NL)** | Dense is ~70 % of decode bytes. 6.08 → ~4.1 GB cuts total bytes ~26 % (**+30–35 % ceiling, INFERENCE**). It also frees ~2 GB of VRAM for experts. IQ4_NL repack is byte-identical and +133 % prefill on gfx906 (Q631). **Quality unmeasured**: needs a KL gate against the published pack | S (quant) + gate | llama.cpp `llama-quantize` with `--tensor-type` overrides (MIT); mx repack (Q631) |
| 5 | **DSpark drafter on the RTX 3070 (CUDA), trunk on the MI50s (HIP)** | Takes ~8 GB off the MI50s, which is enough to make the Coder fully resident (§0 deficit 6–7 GB). DSpark gain *with resident experts*: EXTERNAL dsx MI325X **1.4–1.7× on code, 1.0–1.2× on prose, 0.94× short story** (Q1220); DeepSeek reports 60–85 % per-user gain vs MTP-1 (Q1229). With CPU experts it does not pay (dsx, Q1222; also Q411). Verify windows read the dense 5.5 GB once for ~3 accepted tokens. That is the key multiplier for this dense-heavy model (INFERENCE) | M–L | Strata DSpark path (MIT, Q412); llama.cpp `--dspark` (#31086 merged 2026-10-25, Q1234); paper arXiv 2607.05147 |
| 6 | **Calibration-ranked placement: hottest experts in VRAM; the ~10 % cold tail as CPU-computed experts in RAM, overlapped; optional adaptive swap** | Makes the 6–7 GB overflow cheap. Per token ≈3 % of picks ≈ 7 × 8.6 MB ≈ 60 MB of CPU reads, ~1.5 ms at ~40 GB/s, in parallel with the GPU (INFERENCE). EXTERNAL dsx (2× 3090, 12700K, 128 GB): ranking + adaptive cache raised VRAM-served picks 43→73 % (code), prose 26.0→29.9 t/s; CPU-thread changes 12.5→31.5 t/s (Q1222). The adaptive cache *hurt* on a 5090 + DDR5 rig (12.0→7.6, Q1222), so this needs an A/B | M | dsx `--rank expert-rank.json`, `docs/placement.md` (MIT; Q1221); ktransformers `--kt-num-gpu-experts`, KT-Kernel with AVX2+FMA (Apache-2.0; Q1219) |
| 7 | **Engram: row cache in RAM + NVMe misses, deterministic prefetch at token sample time; prefetch draft positions during DSpark verify** | Prevents Engram from becoming a stall: 48 rows/token. At Strata's 90.9 % row-cache hit rate (Q412), ~4–5 random NVMe reads/token ≈ 250 IOPS at 50 t/s, which is trivial. Prefetch hides the ~0.1 ms latency behind layer 0. EXTERNAL dsx: Engram prefetch 6.2 → 0.6 ms/token (Q1222). FP8 Engram projections +1.6 % at a KL cost (Q1222) | S–M | Strata dsv41 row cache (MIT, Q412); SGLang host-table gather with huge pages (`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE`, Apache-2.0; Q1235); `deepseek-ai/Engram` reference (license not checked) |
| 8 | **Exploit CED/SWA bounded replay and persistent tiny KV for agent turns** | Not a decode gain; a turn-latency gain. Prefill runs only the encoder half: SGLang measured 1.56× prefill (8× H200) / 1.37× (4× GB300) from decoder tail-only, with equal AIME accuracy (Q1235). Persisting the 890 B/token global KV per session means no re-prefill after restarts (233 MB at 262 K). **Trap:** llama.cpp #30944, single-token corruption on cached-prefix reuse tied to Engram n-gram history (Q1233) | S–M | SGLang V4.1 (Apache-2.0); DeepInfer persistent-KV design (Apache-2.0 per a secondary source, Q1204) |
| 9 | **CSA2 sparse attention kernels for gfx906: shared-KV MQA tile (load each selected latent once, serve all 64 heads), FP4 KV decoded by 16-entry LUT, histogram top-k (4096 bins + block suffix scan)** | Keeps long-context decode flat; at 262 K, attention bytes are <1 % of weights (§0). The risk is ALU/latency, not bytes. Top-k selection over 262 K entries ×4 scanning layers needs a good select. llama.cpp's HIP FA tile has a 576/512 DeepSeek case with AMD occupancy fixes, but gfx906 is not confirmed (Q1237) | M | dsx prompt top-k (MIT, Q1220); FlashMLA / DeepSelect algorithms (SM90/100 code, not portable; MIT per repos, not re-read); AndyAnttle GQA tile sharing (MIT, Q1114) |
| 10 | **Cold-tier mixed precision: hottest experts IQ2_XXS, coldest at IQ1_M (1.75 bpw)** | Alternative to #5/#6 for closing the 6–7 GB gap. All 7,680 Coder experts at 1.75 bpw ≈ 56 GB (INFERENCE), so everything fits. EXTERNAL FLE hot IQ2_XXS / cold 1.75 bpw split: 53.4 t/s on RTX PRO 4500 32 GB + 128 GB (Q406; FLE source not found, Q1239). **LEAD:** whether the Coder's experts are byte-identical to the full ladder's (i.e. can be swapped per expert) is unverified | S (loader) + gate | ISTA GSQ-RCO ladder (IQ1_M set, Q301); dsx T16 tiers (MIT, CUDA/CPU; Q1222) |
| 11 | **Tail-skip / dynamic top-k (drop low-weight routed experts)** | Only routed bytes shrink (~27 % of resident bytes), so the gain is smaller here than on RAM-bound rigs. `--experts 5` gives ≈−4.5 % bytes (INFERENCE). EXTERNAL: Abyss tail-skip +34 % for KL +0.007 on R9700 (RAM-bound); `--experts 5` +17 % on 1× MI50 RAM-bound (Q409, Q411) | S | Strata `--experts N` (MIT); Abyss (Q407) |
| 12 | **3070 as prefill engine (PDHyperMix-style P/D disaggregation)** | Prefill only. EXTERNAL on our hardware class with Flash-Next: 3070 (16 GB modded) prefill 1,533–1,681 t/s, MI50 decode 39–47 t/s (Q190). For V4.1 the encoder experts (~33 GB) would have to stream over Gen3 (~12 GB/s, Q1222): ~2.8 s per chunk, so it helps only for large chunks (INFERENCE). It also conflicts with #5 for the 3070's 8 GB | L | PDHyperMix-Strata-gfx906 (MIT; Q91, Q190); Strata PR #4819 (Q172) |
| 13 | **CPU/3070 deferred experts (`--defer-rank`)** | Only matters if a CPU tail remains (#6). EXTERNAL dsx: +13 % decode for +0.029 KL (Q1222). Changes the computation, so it needs a gate | S | dsx (MIT) |

### Not applicable or low value here (DeepSeek playbook, Q1201/Q1204/Q1206/Q1215)

- **DeepEP** (EP all-to-all over NVLink/RDMA), **EPLB** (multi-node expert load balancing), **DeepGEMM**
  (FP8/FP4 tensor-core GEMM, Mega-MoE): these assume SM90/SM100 and expert parallelism. With a layer split on
  two cards, per-card expert balance is irrelevant. What transfers is the *idea* of ranked placement (#6).
- **DeepInfer**: SM100 and Ascend 950 only (secondary source, Q1204).
- **SGLang/vLLM ROCm**: MI355X (gfx950) only. HiCache is not offered on ROCm (Q1215).
- **Next-layer expert prefetch into the GPU**: dsx measured it as a loss (33.1 → 25.3 t/s); reading predicted
  experts into the cache also lost (Q1222). MoBiLE / DraftExpert / pre-gating (Q1230, Q1240, Q1241) target
  offload-bound rigs. They are irrelevant once the trunk is resident and would cost accuracy (MoBiLE: GSM8K
  −3 to −7 points).
- **Mixed CUDA+ROCm via llama.cpp RPC/Vulkan**: no published same-box CUDA+HIP MoE benchmark exists (Q1223).
  Vulkan cross-vendor works but is slow on gfx906 (Q411). `GGML_BACKEND_DL` loads backends as separate `.so`
  plugins, but a CUDA+HIP pair in one process is **LEAD** (Q1224). For #5, a hand-written two-runtime process
  (HIP and CUDA in separate shared objects, hidden symbols, pinned-host staging) is the lowest-risk design.
  The cross-vendor payload is ~3 hidden states × 5120 × 4 × 2 B per drafted position.

## 2. Community engines for V4/V4.1 (evidence table)

| Engine | Key trick | Measured (EXTERNAL) | gfx906? | Source |
|---|---|---|---|---|
| **lxe/dsx** (Rust + CUDA; HIP runner for MI325X) | Ranked + adaptive GPU expert cache, CPU experts in parallel, defer-rank, T16 trellis quant (KL 0.196, top-1 80.9 %), hugepage arena, split-K attention | 2× 3090 + 12700K + 128 GB: **41.0 t/s** decode, 1,008 t/s prefill @8 K. 2× V100 32 GB + 108 GB: 21–23 t/s. MI325X fully resident: 110–114 t/s at 4–256 K, DSpark 1.4–1.7× on code | No (gfx942 only) | https://github.com/lxe/dsx (MIT; Q1216–Q1222) |
| **Strata `strata-dsv41`** | Separate DeepSeek engine; `DS4_SPLIT`; Engram row cache; DSpark | 4× R9700 Coder resident 59.2; 1× MI50 (private patches) 23.0 | Not upstream | Q412, Q413 |
| **antirez ds4 (DwarfStar)** | Routed experts streamed from GGUF with a bounded cache; sorted/merged reads; Engram always on disk | M5 Max 128 GB, V4 MXFP4: 11.9/19.3 t/s; 8× L40S 126 t/s aggregate | ROCm = Strix Halo only | https://github.com/antirez/ds4 (own license not stated; GGML parts MIT; Q1213, Q1218) |
| **julianmb/ds4fa** | gfx1151: slab sized to the largest expert; `v_perm_b32` codebook in registers; dp4a dot products; DSpark verify reuses dense weights across 4 columns (+2.1–2.3 %) | Strix Halo, **V4-0731** (not V4.1): 25.3 → 32.0 t/s with DSpark | Kernel ideas transfer; wave32 code does not | https://github.com/julianmb/ds4fa (MIT; Q1214) |
| **llama.cpp `deepseek41`** (#31086, merged 2026-10-25) | In-graph Engram gather; sparse gather (`LLAMA_DSV41_SPARSE`); DSpark drafter | R9700 + 5060 + 128 GB: 6.55 t/s decode, 31 t/s prompt (a remark in the PR thread) | Untested on gfx906; 3× MI50 on V4: 15–16 (Q413) | Q1233, Q1234 (MIT) |
| **ktransformers / KT-Kernel** | CPU MXFP4 experts (AVX2+FMA minimum), `--kt-num-gpu-experts`, dynamic expert update | V4-Flash, 1× 5090: "20+" t/s. V4.1 not listed | No | Q1219 (Apache-2.0) |
| **Xolotl** (Strata fork, CUDA) | Tuned quants, hottest 1,056 experts at 4-bit | 1× 4090 + 128 GB: 25.7 t/s on V4.1 | No | Q276 |
| **Abyss / zephel01 / FLE** | Tail-skip; LDLQ 132G; hot/cold split | 5090: 67.5 coding; PRO 4500: 53.4 | No | Q406, Q407, Q411. FLE primary source not found (Q1239, LEAD) |
| **Unsloth V4.1 GGUF** | Engram mmap'd from SSD (`--load-mode mmap --lazy-mode on`) | No t/s. KL: UD-Q2_K_XL 0.138 / 91.5 % | n/a | Q1227. Its "3× faster" claim has no baseline (LEAD) |
| **0xSero dsv41-flash-offload** | Not found under that name; SGLang Engram-to-RAM recipes exist | — | — | Q1210 (DEAD as named) |

**No published DeepSeek-V4.1 run on 2+ MI50s exists** (Q1228, Q1232; consistent with Q406/Q413).

## 3. Suggested build order (INFERENCE)

1. Start from `strata-dsv41` (MIT) with the q36 gfx906 compat layer. First goal: a correct Coder run on two
   MI50s with the overflow on the CPU (#1 + #6). Gate correctness against llama.cpp `deepseek41` (#31086), using KL
   on fixed prompts.
2. Write the gfx906 IQ2_XXS fused MoE GEMV (#2) and the graph capture (#3). Measure ms/token against the ~10 ms
   bandwidth roof.
3. Run a KL-gated dense re-quant (#4). Then move the DSpark drafter to the 3070 (#5) and A/B DSpark on/off on
   code and prose.
4. Engram prefetch and session KV persistence (#7, #8). Measure decode at populated 32 K / 128 K / 262 K.

Kill criteria: if step 2 cannot reach ≥50 % of the byte roof (≤20 ms/token, i.e. ≥50 t/s ceiling before
overheads), 40–50 t/s needs DSpark to carry it, and on prose it will not.
