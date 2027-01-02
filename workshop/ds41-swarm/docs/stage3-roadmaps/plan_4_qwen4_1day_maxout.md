# Plan 4: Phase 5 — Qwen4 (`Qwen4-35B-A3B`) 1-Day Max-Out (TP=3 + DP=3 + DFlash2)

## 0. Cross-Referenced Quant & Drafter Verdict (Zero Ambiguity)
- **Base Weights (Already on Disk at `/data/vegajet/models/qwen4-35b-a3b`, 37G):**
  - Keep `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` (`34G`, 2 shards) + `mmproj-BF16` (`861M`) + `mtp-Q8_0` (`1.9G`).
  - **Codebase Proof:** `core/quant_repacker.cpp:1227-1237` already maps trunk/attn/shared/HC/`lm_head` to `VJ_Q8_DP4A` (`Q8_0`) and routed experts to `VJ_Q4_DOT8` / `XOR-8 W4` (`~1.95 GB/tok` active, `95.0%` vs `95.3%` BF16, `KLD 0.0375`).
  - **Anti-Regression Lock:** Never upcast `UD-Q4_K_XL` to `UD-Q8_K_XL` (doubles active HBM2 reads `1.95 → 3.58 GB/tok`, `-2.1 ms/tok` penalty, kills `DP=3`, `0.0` benchmark gain).
- **Mandatory Drafter Downloads (`~0.74 GiB` each → `$MNT/ai-active/models/qwen/`):**
  1. `RadixArk/Qwen4-35B-A3B-Dflash2` (**BF16 Safetensors**, `0.74 GiB`, Apache 2.0) — 395M 5-layer parallel block drafter (`K=7` proposals / 8 verified, `4.664` pooled greedy AL, `5.800` GSM8K, `4.933` HumanEval). Repack linear weights to `Q8_0` (`~0.42 GiB`, keep `mask_embedding` BF16→FP32) for `ops/kernels/vj_dflash2.hip`.
  2. `incoai/Qwen4-35B-A3B-DFlash2` (**BF16**, `~0.74 GiB`) — long-context fine-tune of RadixArk's DFlash2; A/B against RadixArk past `40K` context.
- **Optional TP=3 KLD Bonus:** Swap `engram-IQ4_NL` (`11.52 GB`) for `unsloth/Qwen4-35B-A3B-engram-Q8_0` (`21.76 GB`) on TP=3 — matches lossless BF16 Engram KLD (`0.0352`) at `0 ms` extra decode HBM2 streaming cost.
- **Reference Engine to Inspect:** `Luce-Org/lucebox` (RDNA4/3.5 HIP engine hitting `168.4 tok/s` decode & `3,497 tok/s` 114K prefill) for Qwen4 prefill & PLE offloading tricks.

### Dual-Profile Targets
- **Interactive (`--tp 3`):** Raw M=1 **`190–250+ tok/s`** (`4.0–5.25 ms/tok`, up from `125.6 tok/s`), DFlash2 + Suffix Speculative **`350–550+ tok/s`**, Uncached Prefill **`>= 2,000 tok/s`**, Cached Prefix **`>= 10,000 tok/s`**.
- **Multi-Agent Batch (`--tp 1 --dp 3`):** `18.88 GiB/card` (`~12 GiB` spare KV/card, `0` PCIe BAR0 ARs), Raw M=1 **`180–220 tok/s/card`** (`540–660` agg), Continuous Batching + MTP **`1,200+ tok/s` aggregate**.

---

## 24-Hour 4-Block Execution Plan

### Block 1 (Hours 0–3): Wire Into `golden-v75` Spine & Per-Rank MRI
- **Pi DeepSeek #1:** Zero cross-repo rebasing needed (`feat/ds41-1214-v25` is already a direct descendant of `feat/universal-engine`, with `VjGdnTree`, `vj_vm_straight.hip`, `xor8_w4`, and `vj_dflash2.hip` in-tree). Wire Qwen4 onto the Phase 3 de-specialized `RawReplay`, `AGENT/AGENT` BAR0, Hot-VRAM socket, `prefix_cache_12g`, and `VJ_PLAN_AUDIT_JSON`.
- **Diagnostic:** Confirm `VJ_Q4_DOT8` / `XOR-8 W4` active everywhere (`1.95 GB/tok`, zero Q8 upcasts) and run 15 s `rocprofv3` + per-rank MRI.
- **Gate:** 4/4 bit-exact parity matching `125.6 tok/s` XOR-8 anchor; `reuse=1 zero_host=1`; exact per-rank latency table logged.

### Block 2 (Hours 3–10): Delete the Known `~5.0 ms` TP=3 Raw M=1 Waste (`125 → 190–250+ tok/s`)
- **Pi DeepSeek #1 (MoE Decouple):** Pull MoE `Gate+Up → SiLU*Up → Down` out of the `63-VGPR` (4 waves/SIMD) monolithic super-kernel into a dedicated `<= 40 VGPR` (6–8 waves/SIMD) streaming kernel (`110 → 450+ GB/s`, `-1.5 to -2.0 ms/tok`).
- **Pi DeepSeek #2 (BAR0 + Skew):** Enable `VJ_AQL_RAW_BAR0_AGENT=1` 64B-strided dual-peer BAR0 AR (`21–28 µs → 9–12 µs/AR`, `-1.0 to -1.3 ms/tok`) + Rank-1-light sharding (eliminating Rank-2 `+20%` row skew).
- **Pi DeepSeek #3 (HC + Top-K):** Fix `norm0`/`hc_post_norm_q8` WG starvation (keep `240 WGs` active) + collapse `topk` (`13–18.5 µs → 3.35 µs/L` Wave64 1-ballot Top-8) + split standalone phase `.hsacos` under `24,576 B` `.text` (`-1.5 to -2.2 ms/tok`).
- **Autotuner:** Sweep `WAVES/TILE/SPLIT_K/SLC` in Hot-VRAM socket.
- **Gate:** 4/4 deterministic parity (including near-tie prompts `"France"/"Spain"/"Germany"` to prove zero `glc`/LDS race flips); TP=3 Raw M=1 `>= 190 tok/s`; DP=3 Raw M=1 `>= 180 tok/s/card`.

### Block 3 (Hours 10–17): Multi-Token Verify + DFlash2 (`350–550+ tok/s`)
- **Astra #1:** Unpark Sidecar 2 (`Eq2` expert-union dedup + `VEGAJET_DEP_RATIO` tail-expert control to prevent `M=5` expert-union blowup `14 → 36` experts) and split `vj_vm_moe_tp_verify_straight` (`20,392 B`) into clean `< 24,576 B` phase kernels with `<= 16 KiB/WG` LDS fusion.
- **Pi DeepSeek #1:** Wire `VjGdnTree` (`kMaxVerifySnap=7`) + `VJ_AQL_VERIFY_BAR0_AGENT=1` + 3-dispatch persistent `blk.40` MTP with Rank-0 local FR-Spec (`0.61 ms` draft).
- **Pi DeepSeek #2 (DFlash2 + Suffix Cascade):** Generalize `ops/kernels/vj_dflash2.hip` from Ornith's 8 taps to **5 taps `[19, 23, 27, 31, 35]`** (`attn_in_next` residual stream, `FcNorm` order per `core/dflash_host.hpp:43`), repack `RadixArk/Qwen4-35B-A3B-Dflash2` BF16 linears to `Q8_0`, and stack `SuffixTrie → DFlash2` using the generalized hybrid cascade. A/B `incoai` DFlash2 at `> 40K` context.
- **Gate:** Bit-exact parity vs. Raw M=1; TP=3 speculative decode `>= 350 tok/s` (`500+ tok/s` with DFlash2 active).

### Block 4 (Hours 17–24): Chunked WY GDN Prefill (`>= 2,000 tok/s`), Prefix Cache & Cert
- **Pi DeepSeek #1–2:** Replace sequential `vj_vm_batch_gdn_kernel` (`70.5 ms`) with Chunked `C=16` WY GDN (`vj_prefill_gdn.hip`, `~12 ms`), wire INT8 Prefill BAR0 AR (`56.1 → ~14 ms`), parallelize low-occupancy HC GEMMs (`65.5 ms`) and GDN/PLE Conv (`23.6 ms`) across all 60 CUs, and cache `rank_dispatches` templates per `M` (`-78 ms` host overhead).
- **Pi DeepSeek #3:** Wire `prefix_cache_12g` (snapshotting GQA KV + GDN recurrent state) + 16-way multi-WG split-KV GQA for flat long-context decode.
- **Certification:** Certify both `--tp 3` and `--tp 1 --dp 3` zero-flag profiles + tag `golden-qwen4-full` (`Uncached Prefill >= 2,000 tok/s`, `Cached Prefix >= 10,000 tok/s`, Raw M=1 unregressed, `0 UE/DE`, `TMem < 65 °C`).

---

## AMENDMENT A (Helium deep-research, 2026-12-18): file:line blockers

### A1. DFlash2 wiring (RadixArk checkpoint: BF16 395.2M, 5 causal GQA layers, B=8, taps [19,23,27,31,35], window 2048)
- `vj_dflash2.hsaco` is only wired in `models/ornith/ornith_gpu.cpp`, NOT in `core/vm_engine.cpp` (only discovered at `spec_discovery.cpp:92`, `vm_engine.cpp:3904`).
- **Blocker 1:** `vj_dflash2.hip:400` `if (cols != 3072u) return;` silently returns for Qwen4 D=2048. `:402-403` hardcode `kN16=192, kNB=96` -> template for D=2048 (`128/64`, sm_x 12->8 KiB). Currently Q8_0 + TP=2 host merge (`:378-449`): extend to TP=3, Q4, FR-Spec `tok_map` (32,768 rows).
- `embed_block` (`:108-130`) hardcodes Q8_0 embeddings; add BF16/FP32 path if needed. `attn` (`:237-348`): `blk_causal=1`, `swa_win=2048`; perf trap of 2-3 `__syncthreads` per key.
- **Blocker 2:** `core/dflash_host.cpp:277-278` `plan_draft_block_mask` turns causal masking OFF when `s_pos+B > 2048` (reverts to bidirectional). Keep `causal_mask = known (0x1F)`; stop defaulting `mode=Bidir` (`dflash_host.hpp:116`).
- **Blocker 3:** draft cap `spec::kMaxDraftTokens=5` (`spec_engine.hpp:70-72`, `dflash_host.hpp:188-190`, `.cpp:432`) -> 7 (B=8); `kMaxVerifySnap=11` already allows M<=12.
- Taps: `dflash_host.hpp:34-35` `kDefaultTaps[8]` -> `{19,23,27,31,35}`, `kDefaultWindow` 4096->2048; sync `dflash_step_ref.hpp:25-36`, `moe_draft_budget.hpp:55-64`. Run `score_tap_shift` candidates {-1,0,1} and `classify_norm_order`. **HC caveat:** tap the reduced `d->mo` entering attention (`vj_vm_straight.hip:969,1250`), not raw 4-stream `hc_buf`.
- SuffixTrie cascade: order exists (`spec_discovery.cpp:33,92`, `spec_cascade.hpp:133-156`); add a `CompanionDflash` branch in `vm_engine.cpp:25141` (currently gated on `dspark && sc_cfg.enabled`), keep `max_draft>=7`, keep `per_rep_sessions>=3` auto-disable.

### A2. Chunked WY GDN prefill is implemented but unwired
- Kernels gated and ready (`vj_prefill_gdn.hip`: wy_split 37 VGPR, 30,848 B LDS). Wired only in `ornith_gpu.cpp`.
- `vm_engine.cpp:22447-22460` `prefill_seq_gdn` branch has 3 bugs: gates on `dt_bias==0 && a==0` (Qwen4 has both, so it falls to 70.5 ms sequential `batch_gdn`); never enqueues `prefill_seq_gdn_normq`; passes raw ptr instead of `fo_scratch/sq_scratch` and omits precomputed `decay_in/beta_in` (softplus/exp with dt_bias/ssm_a). Projected -55..-58 ms on pp511.

### A3. TP=3 Raw M=1 bottlenecks (baseline: straight_w4 7.96 ms vs specialized ornith 5.63 ms)
- [P0] MoE monolith `vj_vm_moe_tp_straight` (`vj_vm_straight.hip:1515-1807`, 63 VGPR/4 waves): 89/240 WGs idle in Phase 1 (`vj_vm_straight_moe.hiph:20-25`); port ornith_super packing and parallel shared-down (`vj_ornith_super.hip:1740-1788,1906-1916`), kBatch=3 prefetch (`:1748-1801`), atomic-free split (`vj_vm_verify_straight.hip:800-818`). Per-expert `make_srd` in row loop and 3 syncs/8-row tile in Phase 4 (`:1698-1780`). Avoid <=24 VGPR cliff (HBM collapses to ~192 GB/s).
- [P0] Replace `s4x4_to_s8x4` (`:27-49`, used at `:330-335,391-397,452-464,547-558,1023-1028,1311-1316,1736-1741,1901-1910,1976-1984`, `vj_vm_straight_hc.hiph`, `_head.hiph`) with `xor8_w4` + `dot32_u4_a8_ptr` from `vj_vm_verify_straight.hip:39-67,158` (bit-exact with `quant_block_q4`, `quant_repacker.cpp:601-616`). Gate on bit-exact parity: `PHASE7_TRACK1_HANDOFF.md:64` notes TP=1 straight_w4 once produced garbled output.
- [P1] BAR0: `ar_tile_hcpost_ss_leaf` (`:645`) does `__threadfence_system()` on all 240 WGs, only last arriver posts flags (`:651-658`); serial HcPost in `tid<64` (`:744-757`; port 4-wave version `vj_vm_verify_straight.hip:1124-1187`); `bar_glc` instead of `tile_flag_post/wait_par` (`:963...1507`); untracked inline-asm loads (`:126-155`) -> `raw_buffer_load`. Do NOT use `vj_ar_fused.hiph` (-38%, unbounded wait).
- [P1] Router: FP32 `rtr_w` (`vj_vm_straight_moe.hiph:45`, 2x bytes) -> BF16/FP16; Phase 2 sequential top-8 on all WGs (`:155-221`) -> Wave64 DPP bitonic.
- [P1] HC norm starvation: when `ss_va==0`, only 4/240 WGs work (`vj_vm_straight_hc.hiph:22-41`); split into hc*8 tiles; 8 serial glc loads (`:50-54`) -> 2x float4.

### A4. DP=3 continuous batching (live, `--tp 1 --dp 3`: 605.7/679.1/734.4 agg tok/s at batch 4/6/8; HTTP 469.3 agg e2e)
- Gaps in `batch_worker_loop` (`vm_engine.cpp:24590-24762`): `core/cont_batch.*` (RadixCache, preemption) not wired (FIFO, `reset_slot` at `:24667`); no mid-prefill cancel; at B==1 runs `step_decode_batch` (92.8 tok/s) instead of K=1 MTP/DFlash2 spec (123 tok/s); cap `max_batch_slots<=11`; layer 0 still on `vj_vm_verify.hip` bytecode.

### A5. Reorder Block 3: fix DFlash2 blockers 1-3 BEFORE wiring the SuffixTrie cascade; fix GDN prefill gate bugs at start of Block 4.

---

## AMENDMENT B (external technical audit, 2026-12-18 19:13) — provenance-tagged
Tags: **[VERIFY]** confirm locally, **[RESEARCH]** unproven external claim, gate with an A/B.

### B1. Make `engram-Q8_0` the TP=3 default [VERIFY on our rig]
Unsloth 32K WikiText: swapping engram-IQ4_NL (11.52 GB) for engram-Q8_0 (21.76 GB) improved KLD 0.0375 -> 0.0352 at ~0 VRAM and no decode cost (a community MI50 run reported using `-ot per_layer_token_embd=CPU`). Keep it in host RAM with `madvise(MADV_HUGEPAGE)` (2 MiB pages) to avoid TLB storms. Budget: 21.76 GB host RAM next to the 12 GiB prefix cache fits 62 GiB; check swap behaviour.

### B2. DFlash2 additions beyond the 8->5 taps patch [VERIFY each]
- **Position-indexed 2,048-slot context-KV ring** (slot = pos mod 2048; ~10 MiB at 5,120 B/tok BF16) so only newly committed tokens are encoded each step. Lucebox reported the draft step dropping 9.9 -> 2.4 ms on another model; our current design re-encodes the feature window.
- Tap `attn_in_next` (quant-mind: 3.26 tok/step vs 2.36 mean-of-4-streams, 2.04 same-layer input, 1.08 MLP output).
- Config guards: accept `is_causal: true`, `num_target_layers: null` in RadixArk config; keep ring alignment (round_up(4+7, 4)=12 rows).
- Quantize only the 36 linears (fc + 5 layers x q/k/v/o/gate/up/down) to Q8_0 (~0.42 GiB); keep both 248,320x256 candidate-selector codebooks, grouped convs, norms, `mask_embedding`, draft KV in FP16/BF16.
- Combine with Amendment A blockers (D=2048 check at `vj_dflash2.hip:400`, causal-mask bug at `dflash_host.cpp:277`, draft cap 5->7).

### B3. Verify expert-union blowup at M=8
Our trace: verify 12.1 -> 19.8 ms from M=2->5 (14 -> 36 unique experts); M=8 may reach ~45–55. Mitigations: Eq2 wave-ballot union dedup, phase kernels <12 KB LDS, adaptive verify length (K_eff 3..7 chosen by expected throughput), keep lossy `VEGAJET_DEP_RATIO` opt-in only. Realistic targets (RadixArk AL: HumanEval 4.93, GSM8K 5.80, MT-Bench 3.01): **code/math 350–500 tok/s, prose 240–320 tok/s** (not a flat 350–550).

### B4. Candidate checkpoints to A/B (30-minute task each, after the main work) [RESEARCH]
- `QUASAR-QAT/Qwen4-35B-A3B-GGUF:Q4_K_M` (21.54 GB, QAD-trained; author-reported lower tail KLD vs Unsloth; community notes occasional prompt-specific reasoning skips). Our repacker takes Q4_K, so ingestion is plausible.
- `Lucebox/LuceQwen4-35B-Fast-GGUF:UD-Q4_K_XL` (reasoning-compressed; -50.6% output tokens, +MTP acceptance 74.7->77.6% reported).
- `incoai/Qwen4-35B-A3B-DFlash2` (long-context fine-tune) vs RadixArk past 40K.
- Gate: KLD vs BF16 teacher + our 6-domain eval + tool-call check; keep UD-Q4_K_XL unless clearly better.

### B5. Kernel/engine harvests [RESEARCH]
- `centlakestefan/llama.cpp-mi50` (GCN prefill GEMMs: Qwen4 PP 1,128->1,365 tok/s on 1x MI50; short-row Wave64 wave-spread down-proj 25.9->14.4 us; skipped-expert -1 slot guard; **q8_0 KV sparse-skip fix: 13.3->44.1 tok/s at 256K**). Use for `ff_local` 512–768 and for auditing our own Q8 sparse KV decode flatness at 16K/64K/128K/256K.
- Lucebox: SWA 2,048-slot ring skip; tool-prefix cache; KVFlash/PFlash only as optional later phases.
- Re-test `VEGAJET_PREFILL_W4A4=1` (was 34% slower at 901.9 vs 673.0 ms) after GCN tiling.

### B6. DP=3 memory
Per-replica weights 18.88 GiB + DFlash2 0.42 + ring ~0.01 = ~19.3 GiB/card (~11 GiB/card KV). Share prefix cache across the 3 workers via `shm` (Plan 2 B4) to avoid 3x host RAM. Wire `cont_batch` (RadixCache/preemption), and at B=1 fall back to K=1 spec (123 tok/s) instead of `step_decode_batch` (92.8).

### B7. TP=3 weights per rank
~8.8 GiB/rank (XOR-8 W4 experts + Q8 trunk) + DFlash2 0.42 => ~21 GiB/rank free for 1M Q8 KV + GDN state. [VERIFY with `vegajet plan --tp 3 --audit-json`.]

---

## VERIFICATION RESULTS for Amendment B (19:16)
- Nothing in B1–B7 could be verified offline except repo-side facts already in Amendment A (DFlash2 `cols != 3072` check, causal-mask bug, draft cap 5, unwired chunked GDN prefill). Engram-Q8_0 KLD, QUASAR-QAT, LuceQwen4-Fast, ring-cache speedups, and llama.cpp-mi50 numbers are external/unverified: keep them as A/B gates, not assumptions.
