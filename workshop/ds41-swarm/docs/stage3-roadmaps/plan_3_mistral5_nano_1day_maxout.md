# Plan 3: Phase 4 — Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) 1-Day Max-Out

## 0. Cross-Referenced Quant & Source Verdict (Zero Ambiguity)
- **Take Official Safetensors (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 58.94 GiB)** — **do NOT use any GGUF** (`UD-Q8_K_XL`, `UD-Q4_K_XL`, `Maya-M/S`, `ox-ox`, `mrfakename`):
  - **Codebase Proof:** `core/quant_repacker.cpp:544-546` has **zero** GGUF MXFP4 decoder, whereas `tools/vj_fp8_pack.cpp:318-335` + `core/fp4_ue8m0.hpp` **already decode native `E2M1 + UE8M0` (MXFP4) and FP8 safetensors bit-exact**.
  - **Staging Paths:** Download raw safetensors (`58.94 GiB`) to `$MNT/d/models-raw/mistralai-NemoChonk-Nano-95B-A7B-Preview/` (223G free), and write the packed `.vjpack` (`~67.9 GiB`) to `$MNT/ai-active/models/mistral/nemochonk-nano-95b-vjpack/` (203G free).
- **Open-Source Blueprints to Hand to Agents on Hour 0:**
  - `ggml-org/llama.cpp` PR `#35028` (merged into master Dec 17 by `ngxson`) — exact Gated DeltaProduct (GDP) Householder math, Sparse-MQA layout, tensor names, and Depth-3 MTP wiring.
  - `ox-ox` / `AtomicChat` BF16 scale guard — **CRITICAL:** Verify in PR `#35028` whether BF16 trunk weights sit next to FP8 rounding-grid scales; **never** multiply BF16 weights by a rounding-grid scale (causes `"le le le"` collapse).
  - `lmcoleman`'s `gufo` extension (HF Discussion #38) — clean AMD safetensors + MTP-3 reference.

### Locked MI50 Target Pack Table (100% Unpruned 95B + Depth-3 MTP)
| Component | Source Format | MI50 Target Format | Est. Total | Est. / Rank (TP=3) |
|---|---|---|---|---|
| 512 Routed Experts (28 MoE layers, top-10) | Native MXFP4 (`44.6 GiB`) | `VJ_Q4_DOT8` (`g32`) / `XOR-8 W4` (`~0.995` cos, `~715 GB/s/card`) | `~47.6 GiB` | `~15.9 GiB` |
| Dense Trunk, 32× GDP, 8× Sparse-MQA, Shared Expert, Routers | Native BF16 / FP8 | `VJ_Q8_DP4A` (`Q8_0`) | `~14.5 GiB` | `~4.8 GiB` |
| 262K Vocab `embed` + `lm_head` | Native BF16 | `VJ_Q8_DP4A` (`Q8_0`) | `~2.3 GiB` | `~0.8 GiB` |
| Depth-3 MTP (`mtp.0/1/2`) | Native BF16 / FP8 | `VJ_Q8_DP4A` (`Q8_0`) | `~3.5 GiB` | `~1.2 GiB` |
| **Total Resident Weights** | **Zero pruning, zero LUTs** | — | **`~67.9 GiB`** | **`~22.6 GiB`** |
| **Free HBM2 Headroom (`30.5 GiB` arena)** | **Plenty for 1M KV + GDP state** | — | **`~23.6 GiB`** | **`~7.9 GiB/card`** |

### Physics Ceiling on 3× MI50 (`~2.52 TB/s` Aggregate HBM2)
- `6.7B` active params @ 4-bit/Q8 hybrid ≈ `~3.7–4.2 GB/tok` (`~1.25–1.40 GB/card`) → HBM2 weight floor `~1.5–1.7 ms/tok`.
- Realistic targets: **Raw M=1 `160–220+ tok/s` (`4.5–6.2 ms/tok`)**, **MTP-3 Speculative `350–500+ tok/s`**, **Uncached Prefill `>= 2,000 tok/s`**, **Cached Prefix `>= 10,000 tok/s`**.

---

## 24-Hour 4-Block Execution Plan

### Block 1 (Hours 0–4): Bring-Up, `vj_fp8_pack` & 2-Layer Twin
- **Pi DeepSeek #1:** Inspect `config.json` + `llama.cpp` PR `#35028`; extend `tools/vj_fp8_pack.cpp` for NemoChonk tensor names (with BF16 rounding-grid scale guard) and pack `~67.9 GiB` `.vjpack` onto `$MNT/ai-active`.
- **Pi DeepSeek #2:** Wire `VmModelDesc` + Rank-1-light head/expert sharding (respecting `<pci-45>` Gen3 x8) + generate 2-layer exact-geometry synthetic twin (`< 2 GB`, `0.8 s` load).
- **Astra #1:** Audit exact Gated DeltaProduct (GDP) linear-attention recurrence, Sparse-MQA indexing, and Depth-3 MTP wiring from PR `#35028`; write single-page kernel spec.
- **Gate:** `VJ_PLAN_AUDIT_JSON` shows `0` fallback warnings; 2-layer twin passes CPU-vs-GPU bit-exact parity; `reuse=1 zero_host=1` confirmed on first boot.

### Block 2 (Hours 4–12): GDP Linear-Attn + Raw M=1 (`160–220+ tok/s`)
- **Pi DeepSeek #1–2:** Implement M=1 GDP linear-attention decode kernel (`<= 40 VGPR`, register-resident state tiles, `0` spills, `glc=1, slc=0`) + Sparse-MQA decode kernel + fuse adjacent RMSNorm/Q8 glue.
- **Pi DeepSeek #3:** Wire 512-expert Wave64 Top-10 router + fused Gate+Up+SwiGLU+Q8 (`VJ_Q4_DOT8` / `XOR-8 W4`) + `VJ_AQL_RAW_BAR0_AGENT=1`.
- **Day-0 Profiler + Autotuner:** Run 15 s `rocprofv3` + per-rank MRI in Hot-VRAM socket; sweep top 3 bottlenecks with 64-variant Python autotuner (`0.7 s/test` hot-swaps).
- **Gate:** 3/3 bit-exact greedy parity; `vj_strict_gate.py` 100% PASS; Raw M=1 `>= 160 tok/s` (`<= 6.25 ms/tok`) with `0 SYSTEM` dispatch fences.

### Block 3 (Hours 12–18): Depth-3 MTP + Suffix Cascade (`350–500+ tok/s`)
- **Astra #1:** Wire native Depth-3 MTP into VegaJet's `M=4` weight-once batched verify path (`VJ_AQL_VERIFY_BAR0_AGENT=1`, `VERIFY_ZERO_HOST`, 4×4 register-tiled W4 MoE + Q8 `lm_head`).
- **Pi DeepSeek #1:** Add GDP `M=4` speculative verify + state checkpoint/rollback (`kMaxVerifySnap`, modeled on `VjGdnTree`).
- **Pi DeepSeek #2:** Attach generalized SuffixTrie + MTP-3 hybrid cascade + Rank-0 local draft shortlist.
- **Gate:** 3/3 bit-exact parity vs. Raw M=1; draft `< 1.5 ms`; `M=4` verify `< 9–11 ms`; general-task decode `>= 350 tok/s`.

### Block 4 (Hours 18–24): Chunked Prefill (`>= 2,000 tok/s`), Prefix Cache & Cert
- **Pi DeepSeek #1–2:** Implement chunked (`C=16..64`) parallel GDP prefill kernel + attach `M=256/512` W4A8 grouped MoE prefill + INT8 BAR0 AR (strictly decoupled from Raw M=1).
- **Pi DeepSeek #3:** Wire `prefix_cache_12g` to snapshot/restore GDP recurrent state + Sparse-MQA KV (`<= 12 GiB` host RAM + NVMe spill).
- **Certification:** Multi-domain quality + long-context NIAH + zero-flag CLI/`vegajet serve` defaults + tag `golden-m5nano-full` (`0 UE/DE`, `TMem < 70 °C`).

---

## AMENDMENT A (Helium deep-research, 2026-12-18): Day-1 blueprint corrections

### A1. Packer work is larger than Block 1 assumed (`tools/vj_fp8_pack.cpp`, `core/safetensors_reader.cpp`)
- No manifest ABI change needed (`NativeFormat::VJ_Q8_DP4A=0`, `VJ_Q4_DOT8=1`, `quant_repacker.hpp:25-26`).
- Add `--fmt q4` for routed experts (`:1057` only parses q3/q2): `codec=Q4Dot8`, `group=32`, check `ne[1]%32==0`.
- Add `Codec::Q8Dp4a` (absent): `convert_q8()` next to `convert_q4()` (`:599-627`), plus `target_name` (`:683`), `stored_bytes` (`:716`, `r*c + align4(r*c/16)`), flags `--trunk-q8 --head-q8 --mtp-q8`, planner `:1279-1324`, verify-pack `:1609-1763`, worker dispatch `:2086`. Keep routers, norms/biases/conv/sinks, embeddings verbatim.
- Fix FWHT bug: `convert_q4()` ignores `job.rotation` but `job.rotated()` can return true; restrict to `Codec::Sub4`.
- Ingestion traps: scale suffix probe lacks `.scales`/`_scales` (`safetensors_reader.cpp:322,334`); `normalize_packed_fp4` (`:335-355`) only accepts dtype `I8` 2-D (add `U8`, 3-D fused expert banks); 1-D/per-tensor scale fallback (`:343-350,434-448`); MTP-3 prefix match `:1211`; pass `--external-min-bytes 0` (default 1 GiB exiles a ~1 GiB lm_head); sanity-check nibble order with `--dump-fp32`.
- **Scale bug (`:494,511-517`):** any 1-byte scale (F8_E4M3, I8, U8) is decoded as UE8M0. Branch by dtype, fail loud on 0xFF (`fp4_ue8m0.hpp:40-43` returns NaN today). BF16 scale guard: reject non-finite/non-positive, and for FP4 require power-of-two (`ue8m0_from_f32_exact`); call `quant::guard_scales()` after packing. This is the packer-side defense for the "BF16 weights + FP8 rounding-grid scale" trap.

### A2. GDP = GDN with virtual micro-steps (replaces "net-new subsystem")
Gated DeltaProduct with n_h Householder steps and decay `[g_t,1,...,1]` is algebraically GDN over `M_virt = M*n_h`, output read every n_h-th step.
- `vj_ornith_gdn_sv8.hip` (decode, ~90% reuse): template `<D, NH, NEG_EIG>`; keep S in VGPRs across `s` loop (`:156-189`); LDS +1–2 KiB; Stage 2 unchanged.
- `vj_prefill_gdn.hip` (~85–90%): fastest is `splitv_batch` (`:228-370`, `fuse_norm=0`) + `normq` (`:378-392`); exact WY path `:411-599` works at `C_virt=16`, gate `emit_fo()` (`:564-571`) on `sub==n_h-1`.
- `vj_spec_gdn.hip` (~95%): depth-3 MTP is M=4; `VJ_SPEC_GDN_MAX_M=16` (`:49`) fits `4*n_h<=16`. Skip `vj_gdn_treewy_verify.hiph` day 1.
- **Verify 5 hyperparameters from PR #35028/config first:** head_dim, hk mapping, conv_k and whether conv is per-substep, beta range (`sigmoid` vs `2*sigmoid` if negative eigenvalues), output gate.

### A3. MoE / router / attention support (512E top-10)
- Day-1 ready: `vj_ds41_router_gemv.hip` (rows<=1024) -> `vj_universal_vm.hip router_topk` (`experts<=512,k<=16`, `:460`).
- Best decode MoE: `vj_vm_moe_straight` (`vj_vm_straight.hip:1809-2007`, no `-DVJ_DENSE_W4`) after 3 fixes in `vj_vm_straight_moe.hiph`: shared-expert gate never runs when `shg_wg>=nwg(240)` (`:20-24,60`), `s_xf float4[512]` caps hidden dim <=2048 (`:28`), `rtr_b` added into logits instead of separate unbiased selection bias (`:56,229`).
- Skip: `router_fused/onepass/super` (384/136 caps), `vj_moe_dot8` (LUT recode), `vj_moe_down_grouped` (256E cap), `vj_prefill_moe_q3_grouped` (Q3, top_k<=8; needs a Q4 prefill variant).
- Sparse-MQA: `vj_vm_gqa_straight` (`:1223-1511`, kv_heads=1; change 256u stride to 512u if head_dim==512; add `sel[t]` indirection) + `vj_ds41_raw_idx_score_select.hip` selector. `vj_ds41_sol_csa` only if single latent K=V=512-d.
- Verify-snapshot cap: `RankState::kMaxVerifySnap=11` (`vm_engine.hpp:586`).

---

## AMENDMENT B (external technical audit, 2026-12-18 19:13) — provenance-tagged
Tags: **[VERIFY]** must be confirmed from the downloaded `config.json`/`params.json`/tensor index in Block 1 hour 0; **[RESEARCH]** unproven claim.

> [!IMPORTANT]
> This amendment contradicts parts of my original Plan 3 table and Block 2. Resolve each [VERIFY] item against the real checkpoint BEFORE writing kernels.

### B1. Expert structure: 2 matrices + clamped squared-ReLU, latent width 768 [VERIFY — blocks kernel design]
Claim: each expert has only `W1 [768->4096]` and `W2 [4096->768]` (no gate matrix), activation `clamp(ReLU(x)^2, 16.0)`, bracketed by dense `routed_expert_down_proj [3072->768]` / `routed_expert_up_proj [768->3072]`; Shortcut MoE (routed experts read pre-mixer state in parallel with the mixer); 3-stream wide residual (3 x 3072) with FP32 scalar weights; 29,696 expert matrices (29 MoE layers incl. 1 MTP x 512 x 2).
- If true, my Block 2 line "fused Gate+Up+SwiGLU" is WRONG: need a 2-matrix kernel with fused squared-ReLU+clamp, and the `vj_vm_moe_straight` 3-matrix assumption (Gate/Up/Down) needs a 2-matrix mode. Short K=768 -> use 8/16-lane sub-wave packing.
- Count check: 29 x 512 x 2 x 768 x 4096 = 93.4B params, consistent with the "93.416B routed" figure.

### B2. Corrected size and bandwidth (replaces ~67.9 GiB table) [VERIFY, arithmetic is consistent]
| Component | Params | Format | Size |
|---|---|---|---|
| Routed experts | 93.416B | VJ_Q4_DOT8 g32 (4.5 bpw) | ~48.9 GiB |
| Trunk/GDP/Sparse-MQA/dense FFN/shared/embed/lm_head/MTP trunk | ~5.016B | VJ_Q8_DP4A (8.5 bpw) | ~4.96 GiB |
| Routers, GDP decay/beta, indexer wk/weights_proj, residual scalars | ~0.061B | verbatim BF16/FP32 | ~0.11 GiB |
| **Total** | 98.49B | | **~54.0 GiB (~18.0 GiB/rank)** |
- My earlier 14.5 GiB trunk / 67.9 GiB total was overestimated by ~14 GiB.
- **Decode floor is trunk-dominated, not expert-dominated:** active experts are 28 x 10 x 2 x 768 x 4096 = 1.76B params (~0.99 GB/tok at 4.5 bpw) but dense/GDP/shared/head active params are ~4.94B (~5.25 GB/tok at Q8). Total ~6.24 GB/tok (~2.08 GB/card) -> ~3.1 ms floor at ~673 GB/s => realistic Raw M=1 **~145–190 tok/s**, NOT 160–220+ by default.
- Speed variant: selective VJ_Q4_DOT8 on GDP/dense FFN/shared (keep lm_head, embeddings, Sparse-MQA at Q8): ~4.2 GB/tok, ~2.1 ms floor. A/B gate: take it only if KLD <= ~0.015 vs Q8 trunk.
- KV: 8 Sparse-MQA layers at FP8/Q8 ~5 KiB/tok replicated => ~5 GiB/rank at 1M (0.63 at 128K); GDP state tiny (~24 MiB). Spare ~7 GiB/rank at 1M. Optional Pixtral ViT ~3.4 GiB on Rank 0.

### B3. Sharding [VERIFY head counts]
16 Q / 1 KV sparse-MQA (d=256, NoPE, topk 2048) does not divide by 3: shard Q heads 6/4/6; GDP 24 QK/V heads 9/6/9 (Rank-1-light 3:2:3 for PCIe x8 on <pci-45>). Ensure no silent `replicate_mixer`.

### B4. Reference implementations to hand to agents on hour 0
llama.cpp PR #35028 (base arch, <=2048 ctx), **#35025** (eauchs: GDP recurrent replay past 2K, DSA topk 2048, FP8 rounding, MTP), **#35052** (built-in MTP, merged Dec 18), vllm#75326, sglang#59290, mlx-lm#2203 (fused GDP Householder kernel), `lmcoleman` gufo (HF Discussion #38). [PR numbers/status are from the external report; confirm they exist.]

### B5. MTP expectations [RESEARCH]
Reports: fixed K=3 often slower than K=1–2 (RTX PRO 6000 k=1 110.7 vs k=3 84.6 tok/s; step-3 acceptance ~33% on Strix Halo). Do not promise 350–500 across the board. Revised targets: **general ~220–350 tok/s, code/JSON ~350–450 tok/s**, via adaptive K in {1,2,3} + SuffixPool cascade + low-rank draft head for the 262K vocab. KLD ladder for REAP on Nano (sh0wie): 448/512 KLD 0.042, 384/512 0.119, 192/512 1.03 — i.e. do NOT prune Nano.

### B6. Ordering fixes in the Block plan
- Block 1: add sequential `pread` + UE8M0 exponent-spread scan + BF16 scale guard to the packer step (see Plan 2 B3).
- Block 2: add 2-matrix latent MoE kernel and 3-stream residual prologue/epilogue; A/B Q8 vs selective-W4 trunk.
- Block 3: adaptive K (gate on measured acceptance per domain), low-rank draft head optional.
- Block 4: GDP chunked prefill as 3-Householder DPLR (virtual micro-step mapping from Amendment A still applies).

---

## VERIFICATION RESULTS for Amendment B (19:15)
- **Partially supported by web search:** latent shortcut MoE with 768-wide latent space, experts use `w1`/`w2` projections, squared-ReLU activation (not SwiGLU/SiLU), 512 experts top-10 + shared. This agrees with B1. The search summary is vague about whether `w1` is a fused gate+up, so **still confirm from the real tensor index** (count tensors per expert and shapes) before kernel work. Strongly suggests my original "Gate+Up+SwiGLU" step was wrong.
- **Not verifiable yet:** 54.0 GiB sizing (consistent arithmetic but depends on exact shapes), 61-power-of-2 UE8M0 spread, head counts, PR numbers/status (#35025/#35052), MTP K results. Resolve in Block 1 hour 0 from the downloaded `config.json`/`params.json` and safetensors index.
- `core/safetensors_reader.cpp` already uses `pread` (no mmap stall expected).
