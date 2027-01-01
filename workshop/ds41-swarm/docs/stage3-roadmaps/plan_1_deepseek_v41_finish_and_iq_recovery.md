# Plan 1: DeepSeek-V4.1-Flash-1214 — Production Finish & Phase 2 IQ Recovery

> [!IMPORTANT]
> **Cross-Reference Audit Verdict (Overrides NotebookLM Q2 Suggestion):**
> The pasted NotebookLM log suggested using `VJ_Q2_DOT8` on Gate/Up (`--recipe b`) to fit 192–224 experts. Our actual `w20`/`w26` silicon logs **disprove** that for 1214: `VJ_Q2_DOT8` on `w1/w3` drops `w1` cosine to `0.9121`, doubles FFN `relL2` (`31.96% → 66.36%`), and injects a `+11–13%` radial amplitude bias (`alpha = 1.1321`). **Do NOT use Q2 on routed experts.** Instead, use **all-Q3 (`g64` sensitive / `g128` redundant) + ragged `kept_experts[L]` + `VEGAJET_VRAM_ARENA_GIB=31.0`** + **non-routed KL-LoRA healing**.

## 0. Hardware, Disk & Anchor Baseline
- **Protected Anchor:** `golden-v70-105toks-raw` (`df41fc7` on `feat/ds41-1214-v25`) — **104.99 tok/s** (`9.525 ms/tok`, 100% bit-exact, `TMem = 48–54 °C`). **Non-negotiable:** nothing in Phase 1 or Phase 2 may regress Raw M=1 below `~104 tok/s`.
- **Rig:** 3× MI50 32GB (`<pci-0c>`, `<pci-45>`, `<pci-48>`), symmetric HBM2 (`841.9 / 840.8 / 839.7 GB/s`, `1725/1140 MHz`), Rank-1 (`<pci-45>`) PCIe Gen3 x8 → keep `24/16/24` attention sharding. Keep 3–4 s cooldown between long back-to-back prompts (`<pci-48>` `VrMem1` SMU guard).
- **Pre-Flight Disk Cleanup (`/srv/dev-bulk` is at 97% / 8.7 GiB free):** Reclaim ~129 GiB before building Recipe E by removing obsolete Dec 12–13 archives (`vj-raw-1212-230606` 43G, `vj-product-8h-20261213-1125Z` 27G, `vj-r2-1212-161834` 19G, duplicate `models/flint-q8` 40G). **Preserve** `w7-calib-corpus/` and `w25-rolling-razor-scorer/*.vjscore`. Stage Recipe E pack on `$MNT/ai-active` (203G free).

---

## Part A: Phase 1 Finish (`golden-v75-ds41-full`)

### Step 1.1 — Land Wave 72–74 Integration & Zero-Flag Defaults
1. Integrate remaining verified patches on top of `df41fc7`:
   - `w72_pi_prefill_m256` + `w73_pi_prefill_decouple_raw` + `w74_astra_prefill_2500_ced_and_ar` + `w74_astra_prefill_true_batched_trunk` (once 3 LDS GEMM kernels pass `<= 48 VGPR` gate).
   - `w72_pi_verify_bar0_agent_skipidx` (`VJ_AQL_VERIFY_BAR0_AGENT=1`, BF16 `VERIFY_ZERO_HOST`, `SKIP_IDX_SHORT=1`).
   - `w72_pi_dspark_turbo` (SuffixTrie + DSpark hybrid cascade + `ds41_fr_spec_32k.bin` shortlist).
   - `w74_astra_mtp_sidepack_and_verify` (`VEGAJET_MTP_OVERLAY=$MNT/ai-active/models/deepseek/v4.1-flash-1214-mtp-overlay`, 128/128 MTP experts + GU12 singleton loader).
   - `w73_pi_prefix_cache_12g` (`<= 12 GiB` host RAM single-copy CSA prefix cache + NVMe spill — already verified live at `82,377 tok/s` for 512-tok hit).
   - `w73_pi_1m_context_audit` (fixes 45 GiB wasted universal-VM KV alloc, `pos=512` ratio-1 CSA off-by-one, `26→4 MiB` score scratch).
2. Wire all winners as zero-flag defaults in CLI and `vegajet serve`.

### Step 1.2 — Phase 1 Certification & Tag (`golden-v75-ds41-full`)
- **Raw M=1:** `>= 104 tok/s` bit-exact (`4fe47a4c...`), zero regression.
- **MTP / Speculative:** General-task DSpark (128E overlay + Suffix cascade) & Suffix M=12 certified.
- **Uncached Prefill:** `>= 1,500 tok/s` (`4K / 32K / 128K`), bit-exact parity.
- **Cached Prefix:** `>= 10,000 tok/s` (`<= 12 GiB` RAM cap).
- **1M Context NIAH:** Live Needle-in-a-Haystack pass at `32K`, `128K`, `512K`, and `1M` tokens with near-0% rot.
- Commit cleanly, tag `golden-v75-ds41-full`, update `HANDOFF.md`, leave `gpuq` idle.

---

## Part B: Phase 2 Intelligence Recovery ("Recipe E" + KL-LoRA Healing)

### Open-Source Blueprints Leveraged (Verified)
- **`cglab-org/DeepSeek-V4.1-Flash-1214-REAP192-7dom-EXL3-3.28bpw`:** Exact 40-layer sensitivity tiers (`L0, L18..22` highest; `L1..5, L14..17, L23..24` medium; rest lowest) + `model.safetensors.index.json` scale-mapping guard.
- **`local-inference-lab` TrellisMX / QAD-v5:** Freeze all routed experts; run KL-divergence distillation strictly on the `~7.0B` non-routed parameters (dense trunk, MLA, shared experts, norms, routers) against sparse teacher logits (`KLD 0.068–0.107`, beating unhealed 4-bit), then merge deltas back (0% decode speed loss).
- **`Omega-Factory` Turbo eval:** Never quantize the 190 GB Engram table (compressing Engram to `Q5_K` cost `-2.5 pp` on MATH-500). Keep `$MNT/h/models-engram/deepseek-v4.1-flash-1214` verbatim FP8.

### Step 2.1 — Wire Ragged Per-Layer `kept_experts[L]` (~120–180 LOC, Zero Kernel Rewrites)
- `tools/vj_fp8_pack.cpp:1479` (`--expert-keep-list`) and `core/vm_weight_upload.cpp:545-547` already parse per-layer `man.prune.layers`, and the router/K7 kernels already take `n_kept` as a runtime kernarg.
- Replace scalar `kept_experts` with per-layer `kept_experts[L]` in:
  1. `core/vm_weight_upload.cpp` (per-layer slab byte offset & router remap table sizing)
  2. `core/vm_lower_ds41.cpp` (per-layer router `n_kept` arg)
  3. `core/ds41_dispatch_hot.cpp` (pass layer `L`'s `n_kept` into router/remap descriptor)
- Verify with CPU unit tests + 15 s `ds41-twin2` parity smoke.

### Step 2.2 — Pack "Recipe E" from Untouched 48/48 Official Shards
- **Source:** `$MNT/e/models-test/deepseek-v4.1-flash-1214` (shards `01–46`) + `$MNT/h/models-engram/deepseek-v4.1-flash-1214` (shards `47–48`, untouched FP8 Engram).
- **Output:** `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-e/`.
- **Exact Byte & VRAM Budget (`VEGAJET_VRAM_ARENA_GIB=31.0`, already clamped at `31.0` in `core/kfd_runtime.cpp:741`):**

| Component | Recipe E Precision & Budget | Est. Per-Rank (TP=3) |
|---|---|---|
| High-sensitivity layers (`L0, L18..22`) | **192–224 experts**, all-Q3 `g64` (`VJ_Q3_DOT8`) | — |
| Medium-sensitivity layers (`L1..5, L14..17, L23..24`) | **144–160 experts**, all-Q3 `g64/g128` | — |
| Low-sensitivity remaining layers | **112–120 experts**, all-Q3 `g128` (`-6.8%` bytes, `~0.002` cos) | — |
| **Total Backbone (`~138–144` avg experts + W4 trunk/MLA/shared)** | All-Q3 (zero Q2 bias) | **~26.80 GiB** |
| **Full 128E DSpark (`mtp.0/1/2`)** | Q3 `g64` (existing 6.1G overlay) or Q3 `g128` | **~1.85–1.95 GiB** |
| **`ctx = 1M` CSA KV + Scratch (W73 patched)** | `ikey + cmp + win ring + 4 MiB scratch` | **1.965 GiB** |
| **Total Resident @ `ctx = 1M` + 128E MTP** | Fits in `31.0 GiB` arena (`~280–380 MiB` free; `~2.25 GiB` free at `ctx <= 64K`) | **~30.62–30.72 GiB** |

### Step 2.3 — Non-Routed Trunk KL-LoRA Healing (0% Decode Speed Cost)
1. Create isolated venv `$MNT/coding/opt/venvs/rocm-kl-lora` (166G free) with a `gfx906`-compatible ROCm 6.4 PyTorch wheel + `peft` (currently only `torch 2.15.0+cpu` is installed).
2. Generate sparse top-k teacher logits over `w7-calib-corpus` (`77,073` tokens across 5 domains: `repo_coding`, `terminal_devops`, `math_reasoning`, `tool_json`, `general_prose`) from the untouched 48/48 shards or official API.
3. Freeze all routed experts; train a small LoRA (`~0.5–1%` params on MLA projections, dense trunk, shared experts, routers, norms) via KL-divergence against teacher logits.
4. Fold/merge LoRA deltas back into the FP8/BF16 source tensors and re-pack Recipe E.
5. **Exit Gate:** Measure exact full-vocab KLD (`vegajet bench --dump-logits` + `eval/kld.py`) and 6-domain `tools/ds41_quality_eval.py` against Recipe D; confirm Raw M=1 remains `>= 104 tok/s` and `ctx=1M` + 128E MTP fits cleanly in `31.0 GiB/rank`.

---

## AMENDMENT A (Helium deep-research, 2026-12-18)

### A1. Phase 1 — Prefill is still mostly serial (do this FIRST, before M=512 / 64x32 GEMM)
- Live `w74_live/prefill_trunk_server.log` (18:30): M=256 emits **12,800 pkts / 592 BAR0** vs the ~1,040–1,240 pkts / 80 BAR0 a truly batched prefill needs.
- ~80% of packets = one unbatched 40-layer op; the 2 Engram layers (L1, L14) add `2*M` BAR0s.
- Suspects (add a counter print for which tag hits `!batched`): `promote()` `core/vm_engine.cpp:19174-19289` (missing `kTagEngramGather`, `kTagEngram`, padded `ekv_local`), `emit_k7_hc_post` `:19958-19976`, `router_batch` `:19359-19369`/`:5048-5053`, `woa_v2_stride` `:19372-19393`.
- Estimated (not measured): ~1,270–2,210 tok/s once fixed.
- Then: `ar512_after_w72.patch` (M=256->512, MoE roofline ~2.5k->~4.9k tok/s) and a 64x32 LDS W4A4 GEMM (`core/ds41_prefill_trunk.hpp:237-241`). `vj_mla_flash_prefill.hsaco` is unwired (low priority).

### A2. Raw M=1 host gap (9.525 ms wall vs 8.67 ms GPU)
- `submit_ms` ~0.285–0.318 ms: per-token `memcmp` over ~330 packets + 62 B x 330 AQL rewrites (`core/kfd_runtime.cpp:3124-3228`, `core/vm_engine.cpp:26745-26804`). Fix: dirty-word offset-list patching. Est. -0.25..-0.45 ms/tok (~109–113 tok/s).
- `upload_ms` spikes 0.018 -> 0.226 ms (max 3.4 ms) on a fixed 4-call/69 KB copy; cold-SATA Engram 1.0–1.24 ms vs 0.04 warm.

### A3. MTP / verify
- Promote in `core/ds41_defaults.hpp`: `VJ_AQL_VERIFY_BAR0_AGENT=1`, `VJ_DS41_SKIP_IDX_SHORT=1`, `VJ_DS41_VERIFY_ZERO_HOST=1` (est. -0.8..-1.25 ms/step).
- Install w74 GU HSACOs (gu4/gu6 from `w74_astra_mtp_sidepack_and_verify/hsaco/`, gu12 from `rank6/`; keep incumbent down12).
- 128/128 MTP overlay live-verified: mean_accept 0.75->0.94 and 2.05->2.56 (~+25%), total weights 90.66 GiB fits 30.8 GiB arena.
- Reality check: verify is 2.0–2.7x above the 715 GB/s floor (M=4 26.3 vs 9.5–10.9 ms; M=12 52.4 vs 21.8–25.7 ms). 300+ tok/s needs trunk+wo_a (3–4x slow), BAR0 AR (2M unbatched Engram gathers), and HC/norm cut; suffix verify may need M=16–24.

### A4. Phase 2 split
- **Phase 2a (fast, ~15 LOC host, 0 kernel changes):** per-layer `kept_experts[L]` is ~95% wired (packer `vj_fp8_pack.cpp:889-920,1160-1278`, loader `vm_weight_upload.cpp:470-519`, K7 kernels take `experts` dynamically).
  - Host edits: `core/ds41_bringup.cpp:168-176` (unconditional `packed_router_rows`), `core/vm_lower_ds41.cpp:1203,1229,1234` (per-layer `n_experts`), `core/vm_lower_ds41_report.cpp:107`.
  - Hardcoded-136 fast routers (`router_onepass/super/136_ultra/dpp_136`, `verify_router_v2/v3`, `verify_batch_boundary`) don't match non-136 layers; they fall back to dynamic `verify_router_onepass` (6..384) or 2-launch path. Verify fallback at `vm_engine.cpp:20800-20850`. `router_logits_r3k6` only for 129..192 rows.
  - Build non-uniform `model.recipe_e.vjscore` from `w25-rolling-razor-scorer/layer_scores/layer_*.json` (<1 s CPU). Top-136 mass: worst L19 74.7%, L23 75.0%, L05 81.5%, L20 83.4%, L21 83.6%; most redundant L39 93.8%, L01 93.1%, L38 91.7%, L02 89.0%. Shift experts from the latter to the former, total <= 5440.
  - Existing tests assert kept==136 (`tests/test_ds41_pack_dryrun.py:11`, `test_ds41_attn_chain_dryrun.cpp:75`, `test_ds41_mtp_prune_remap.cpp:97`): keep for Recipe D, add a separate non-uniform test.
- **Phase 2b (~150–235 LOC + HSACO rebuild):** per-layer g64/g128. Packer needs only ~25–35 LOC (`--group-g64-layers`, edits at `:939,975,1033-1041,1309-1311,1420`; Job/IndexEntry already per-job). Downstream hardcodes g64: `ds41_bringup.cpp:319`, `subwave_upload.cpp:17-30`, `vm_engine.cpp:2706,8704`, `vm_ds41_dispatch.cpp:1835,2062,2085,2124`, `ds41_dispatch_hot.cpp:1596`, and all K7/verify MoE kernels. Expanding g128->g64 at upload saves 0 VRAM.
  - Byte math (dim 5120, inter 768): g64 expert 5,161,008 B, g128 4,792,368 B (-7.14%). 34 layers g64->g128 at 136e saves 1.705 GB (0.568 GB/rank) = ~330 extra g64 experts on L0,L18..22 (136->~191 each).
- **KLD gate gap (~40–60 LOC):** `--dump-logits` only wired for ornith (`cli/bench.cpp:1149`); DS41 only has `--dump-hidden` (`:747`). Wire VJLG v1 / `VEGAJET_LOGITS_DUMP` (`core/sampler_stack.cpp:172-200`) so `eval/kld.py` measures real KLD.
- Real-activation rescoring: `tools/vj_expert_score_ds41.py --calibration DIR` with `--dump-hidden` captures (w25 proxy uses embeddings through ffn_norm, `REPORT.md:185-186`).
- No trunk/router/norm healing scripts exist anywhere: KL-LoRA tooling must be built (ROCm torch+peft venv still missing).

---

## AMENDMENT B (external technical audit, 2026-12-18 19:13) — provenance-tagged

> [!WARNING]
> Source is an external report (not our silicon). Tags: **[OURS]** consistent with our measured data, **[VERIFY]** must be checked in code/on rig before acting, **[RESEARCH]** unproven open-source claim, run only as an A/B track with a gate.

### B1. Budget correction to Recipe E table (Step 2.2) [OURS]
- Our own W73 measurement: uploaded weights at 136 experts = **27.999 GiB (Rank 0/2), 27.691 (Rank 1)**, not ~26.8. My Step 2.2 "~26.80 GiB backbone" was wrong.
- Honest sum at 136e: 27.999 + 128E DSpark (~2.0–2.3, incl. MTP trunk) + 1M KV 1.965 + verify M=6 workspace ~0.27 = **~32.2 GiB > 31.0 clamp.** Any ragged plan averaging >136 experts at Q3 g64 overflows unless bytes are freed first.
- Per-expert bytes: Q3 g64 15,482,928 B; g128 14,377,008 B (-7.14%, not 6.8%). Also corrects earlier "g128 needs zero kernel rewrites": `vj_sub4_dot8.hip` and K7/verify kernels hardcode g64.
- Rule: **free bytes first (B2), then spend them on experts.**

### B2. Free VRAM before adding experts
1. **FP4/MXFP4 `ikey` compression [VERIFY first]:** claim is our `ikey` (~1,280 MiB @1M) is stored at 4 B/elem while DeepSeek's native layout is MXFP4 (68 B/entry; paper total 890 B/tok vs our 2,000 B/tok per w73 audit: cmp 720 + ikey 1,280). Check the actual ikey dtype/stride in CSA2 KV alloc and the indexer kernels. If true: 1.965 -> ~0.88 GiB/rank (**+~1.08 GiB/rank**). Intermediate step: FP8 ikey (132 B/entry, ~+0.93 GiB/rank). Gate with NIAH 32K/128K/512K/1M.
2. **DSpark routed experts at Q2 g64 with energy-matched refit [VERIFY]** (+~0.5 GiB/rank). DSpark is target-verified so error costs acceptance, not correctness; measure acceptance, not just cosine. Do not apply to backbone.
3. Choose MTP trunk sharded vs replicated (0.16 vs 0.47 GiB/rank).

### B3. Packer fix for the Q2 "radial bias" [VERIFY — high value, zero kernel change]
Claim: Recipe B's alpha=1.13 bias comes from naive min-max RTN across a g64 group spanning two block-32 UE8M0 sub-blocks (48.3% of adjacent pairs have different exponents). Offline fix in `tools/vj_fp8_pack.cpp`, ABI-compatible (`PackedVjSub4` already stores FP16 scale/zero): 6-point MSE clip grid {0.60,0.70,0.78,0.85,0.92,1.0} + closed-form energy-matched (s*, z*) refit: s* = sqrt(sum (w-mean w)^2)/sqrt(sum (q-mean q)^2), z* = mean w - s* mean q. Claimed synthetic results: Q3 g64 relL2 25.7% -> 21.7%, alpha 1.03 -> 0.999; Q2 g64 alpha 1.161 -> 1.0005, relL2 59% -> 42%.
- Caveat: synthetic-model numbers; our w20/w26 harness is the real gate. **Re-run w20/w26 audit with the refit on real layer-2 experts** (cos, relL2, alpha, 9-layer cumulative decode relL2). Q2 stays banned on backbone unless 9-layer decode relL2 drops well below 43%.
- Free win regardless: refit on the existing Q3 g64 path (no kernel/ABI change), apply to Recipe E.
- Also harvestable: D2Quant w3/w2 channel scaling; scale-only global reconstruction (freeze codes, refit FP16 scales); YAQA/Fisher calibration ideas.

### B4. Expert allocation method [RESEARCH, replaces "copy cglab tiers"]
- External checkpoints disagree on which middle layers are sensitive (cglab: L0,L18..22 high; Mia-AiLab gives L18–25 its LOWEST bitrate; TensorFold protects L0,L1,L38,L39). Do not hardcode cglab tiers.
- Use our own data: w25 per-layer scores (already complete), then **REAP saliency with renormalized top-k router weights** (arXiv:2510.13999; github CerebrasResearch/reap) and **RCO** budget optimizer (arXiv:2605.00649; github IST-DASLab/RCO) to solve integer per-layer counts under the exact byte budget. Compare to the w25-derived allocation by KLD.
- Calibration corpus: the 77K-token w7 corpus is far too small for healing and too small for stable saliency. Build ~500K tokens (code, SWE trajectories, DSML tool calls, think spans, math, long contexts >2K, prose) rendered through the official `encoding/encoding.py` (Engram ON).

### B5. KL healing plan fixes (Step 2.3) [VERIFY stack, OURS on corpus]
- **PyTorch stack:** stock ROCm 6.4+ wheels dropped gfx906 prebuilt code. Options claimed: ROCm 6.3.4 Tensile + torch 2.7/2.8+rocm6.3; `mixa3607/pytorch-gfx906` image `v2.7.1-rocm-6.3.3` (preferred; newer builds report packet-format crashes on long attention, chunk to 2–4K); `ttdxq/gfx906-vllm` wheels. **Test one tiny matmul + attention fwd/bwd on one MI50 before committing.** (We currently only have torch 2.15+cpu.)
- 77K tokens is ~1,300x smaller than the QAD-v5 reference (100.7M tokens). Plan 5M–20M tokens of sparse top-64 teacher logits (DeepSeek API off-peak or chunked local passes).
- **Train decoder-only:** MindLab study on DS4.1-Flash (CED): rank-16 LoRA (alpha 32, lr 5e-5, 4096 ctx) on decoder blocks **L20–39 only** beat all-40-layer LoRA on held-out loss, and truncating backward at L20 halves compute. Freeze ViT, CPU Engram, frozen L20 KV/compressor writers. Target small attention projections, shared experts, router, norms (not cmp/wq_b/wo_a/routed down).
- Student = frozen quantized model with adapters (full 552B BF16 cannot fit); merge deltas into source tensors, then repack.
- QAD-v5 (local-inference-lab) reference: freeze routed experts, distill ~7B non-routed params, KL 0.068–0.107.

### B6. Phase 1 additions
- **Multi-turn prefix cache [VERIFY]:** DS4.1 chat template drops prior `<think>` spans on turn N+1, which can collapse naive prefix reuse to ~0%. Add checkpoint anchors at system/tool boundary and pre-`<think>` boundary in `prefix_cache_12g`; test with a 3-turn reasoning chat.
- **CED prefill skip [VERIFY, already on your list]:** decoder layers L20–39 need only run on the trailing n_win=128 prompt tokens (~47% prefill FLOPs). Confirm w74 does this.
- `tensor_file_map`: pin to `model.safetensors.index.json` so Engram `wkv.scale` is never double-applied.
- Lucebox "Fast" reasoning-compressed weights (Apache-2.0) claim -21.7% output tokens on DS4.1-1214; check license/provenance before use. Large effective-speed win if it holds.

### B7. Zero-pruning research tracks (gate: beat Track 1 on KLD AND hold Raw M=1 >= 104 tok/s) [RESEARCH]
| Track | Claim | Risk |
|---|---|---|
| FITQ (Morrowmake/fitq, Hadamard+int trellis, ~1 op/weight into v_dot4_i32_i8) | 2.15 bpw, ~221 experts fit 83.7 GiB total | Author-reported KLD; early runtime coverage; needs new <=40 VGPR kernel |
| TensorFold TFQ6/TFP6 (ashhart/TFQ) | all 384/384 experts at 1.15–1.25 bpw fit ~28.4–30.3 GiB/rank incl. DSpark+KV | Own eval shows Overall KL 0.3192, Top-1 85.3%, PPL +19.5%; Code/Math better (92.5/93.8% Top-1). Quality may be worse than Recipe D on prose |
| Ostinato CPU cold-expert execute (arXiv:2611.11533) | 384 experts, hot ~220 in VRAM, cold on 1920X CPU (~0.25 ms/expert) | Projected 64–98 tok/s raw, i.e. BELOW 104 anchor; only as non-default long-context/quality mode |
- Order: B2+B3+B4 (Track 1) -> evaluate; only then spend a kernel sprint on FITQ/TFQ6. Do not start these before Track 1 numbers exist.
- Rejected formats (agree with earlier verdict): EXL3 runtime (ALU wall), GGUF IQ*/UD (LUT stall, overflow), InVRAM (proprietary NVIDIA), TrellisMX/HTR/STQ (non-gfx906 runtimes). Harvest only calibration methods.
- Storage: $MNT/ai-active has 203G. Recipe E (~85) + Nano (54) + Qwen4 extras (~1.5) = ~140 GiB; archive superseded packs to cleaned /srv/dev-bulk before staging a second ~80 GiB pack.

---

## VERIFICATION RESULTS for Amendment B (19:15, read-only)
- **ikey 4 B/elem: CONFIRMED.** `core/vm_engine.cpp:8232` `ikey_stride = idx_dim * 4u` (=512 B/row); `:8336,8339` fixed 512; `:8377,8466` `ikey_bytes = n_max*dim*4`. w73 REPORT.md lines 91–95 list ikey 750+512 MiB. So the ~1.08 GiB/rank saving is real in principle.
- **But it is NOT just an alloc change:** the indexer score/select kernels read ikey as FP32 (`vj_ds41_raw_idx_score_select.hip`, plus the index-tail args at `vm_engine.cpp:8238,8280` and verify CSA kernels). FP4/FP8 ikey requires (a) a quantizing write path in the compressor/index-tail, (b) dequant in raw_idx_score_select and verify variants, (c) NIAH + top-512 selection-agreement test. Treat as a kernel task (est. 1–2 days with the gate), not a 30-minute step. Also note w73: that kernel is a single WG scanning 512 MiB/token at 1M (O(ctx) decode cost).
- **Python/torch: no torch in the default python3**; CPU torch only inside venvs. `$MNT/coding/opt/rocblas-gfx906-tensile-6.3` already exists (a ROCm 6.3 gfx906 Tensile build): good sign for the ROCm 6.3 + torch 2.7/2.8 route. Still unverified that torch GPU works on gfx906; needs a one-card smoke test (requires gpuq; do not run during active waves).
- **Repos exist:** CerebrasResearch/reap (REAP, router-weighted expert pruning), IST-DASLab RCO/GSQ-RCO, Morrowmake/fitq (FITQ). The TFQ link resolves to `ashhart/TensorFold`, which is a Zig inference engine that reads TFQ, not a standalone converter repo: scope TFQ work as "write our own decoder from the spec" and re-check the spec before committing.
- **Not verifiable offline:** energy-matched refit numbers, FITQ/TFQ6 quality, Ostinato, MindLab LoRA findings, QAD-v5 numbers. These remain [RESEARCH]. The refit is cheap to test with our w20/w26 harness.
