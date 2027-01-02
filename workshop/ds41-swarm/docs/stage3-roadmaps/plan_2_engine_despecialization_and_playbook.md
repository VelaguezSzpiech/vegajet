# Plan 2: Phase 3 — Engine De-Specialization & Playbook Extraction

**Goal:** Run a focused **0.5-day sprint** immediately after `golden-v75-ds41-full` (or Recipe E) to extract every Wave 1–75 DeepSeek win into model-agnostic `vj_vm_*` primitives and permanent repo docs so Mistral 5 Nano (Plan 3) and Qwen4 (Plan 4) each take **1 day instead of 1 week**.

> [!NOTE]
> **Zero Branch Merge Debt Confirmed:** Our git audit proved `feat/ds41-1214-v25` (`df41fc7`) is a **direct descendant** of `feat/universal-engine` (`846b9c5`) (`0 behind, 393 ahead`). `VjGdnTree`, `vj_vm_straight.hip`, `xor8_w4`, and `vj_dflash2.hip` are already in the same tree as all Wave 69–74 DS4.1 wins.

---

## Step 1 — Commit Permanent Silicon & Architecture Playbooks
1. **`docs/MI50_GFX906_LAWBOOK.md`** (Hard Silicon Laws & Banned Dead Ends):
   - **Occupancy vs. Fusion:** Weight-streaming GEMVs must stay `<= 40 VGPR` (6–8 waves/SIMD), `0 B` spills, `0 v_mul_lo_u32` in hot loops, `>= 12–16 WGs/CU`, `<= 16 KB` L1I sweet spot (`24,576 B` hard `.text` cap). Reserve fusion for low-byte glue (RMSNorm, HC/mHC, RoPE, Top-K, BAR0 AR epilogue).
   - **AQL Fence & Memory Scope:** All UC-mailbox BAR0 collectives use `AGENT/AGENT` acquire/release (with fail-closed `bar0_uc` audit), eliminating `160–326` `SYSTEM` L2 flushes/step. Intra-GPU tile flags use `glc=1, slc=0`; large streaming weight loads use `slc=1` non-temporal hints.
   - **Replay & Zero-Host Audit:** Verify `reuse=1 zero_host=1` on Day 0 for **every** embedding dtype (`BF16`, `FP16`, `Q8_0`, `W4`). Never gate kernel loading on secondary flags that silently disable replay.
   - **Asymmetry & Anti-Skew:** All 3 MI50s are HBM2-symmetric (`841/841/840 GB/s`), but Rank 1 (`<pci-45>`) is PCIe Gen3 x8 → shard heads/experts on natural group boundaries with a lighter Rank-1 slice (e.g., `24/16/24`) and always log per-rank MRI.
   - **Quantization Law:** Never double-quantize IQ2/IQ3 GGUFs; never use `VJ_Q2_DOT8` on FP4-UE8M0 experts without bias proof; never upcast 4-bit models to `VJ_Q8_DP4A` when native `VJ_Q4_DOT8` / `XOR-8 W4` fits.
2. **`docs/VEGAJET_REUSE_MATRIX.md`**:
   - Inventory every high-speed subsystem (`RawReplay`, `AGENT/AGENT` BAR0, `vj_ds41_verify_seed_bf16`, `prefix_cache_12g`, `M=256/512` grouped MoE prefill, `M=4/6/12` batched verify, SuffixTrie + neural drafter hybrid cascade) and mark its exact descriptor interface.

---

## Step 2 — De-Specialize the 5 High-Value DS4.1 Subsystems
Strip hardcoded DS4.1 dims (`n_embd=5120`, `vocab=129280`, `n_expert=384/136`, `hc=4`, `kv_source=[2,8,14,20]`) into generic `VmModelDesc` fields:
1. **`RawReplay` & Zero-Host Seed (`core/vm_engine.cpp`, `vj_ds41_verify_seed.hip`):** Promote `ZeroSeed::{Bf16, Fp16, Q8_0}` and `reuse=1 zero_host=1` to a generic model-agnostic path.
2. **`VJ_AQL_RAW_BAR0_AGENT=1` & `VJ_AQL_VERIFY_BAR0_AGENT=1` (`core/kfd_runtime.cpp`):** Already largely in `kfd_runtime.cpp`; expose a clean model-agnostic toggle so Mistral 5 Nano and Qwen4 get `0 SYSTEM` dispatch fences on Hour 1.
3. **`core/prefix_cache_12g.{hpp,cpp}`:** Generalize the snapshot payload from DS4.1 CSA regions (`cmp + ikey + win ring`) to a generic `PrefixStateRegion[]` descriptor so it snapshots **KV + linear-attention recurrent state** (GDP for Mistral 5 Nano, GDN for Qwen4) under the same `<= 12 GiB` host RAM + NVMe spill cap.
4. **SuffixTrie + Neural Drafter Hybrid Cascade:** Generalize `w72_pi_dspark_turbo`'s `0001-vm_engine-dspark-suffix-cascade-hybrid.patch` so it wraps **any** neural drafter (DSpark, Mistral MTP-3, Qwen4 `blk.40` MTP, or Qwen4 `DFlash2`).
5. **`VJ_PLAN_AUDIT_JSON` (~100 LOC in `core/vm_engine.cpp`):** Emit a JSON audit on first boot listing every rejected fast-path matcher (`file:line`, actual vs. expected dtype/shape) so silent fallbacks (like the BF16 RawReplay bug) are caught in Minute 1.

---

## Step 3 — Package `tools/day0_bringup_kit/` (The 100× Fast-Loop Template)
Consolidate the exact Wave 69–74 fast-loop tools already in `/srv/dev-bulk/vj-ds41-swarm/fast_lab/` into a single reusable kit:
- **2-Layer Exact-Geometry Synthetic Twin Generator** (`< 2 GB`, `< 1 s` load, tests 3-card BAR0, AQL replay, and prefill parity in 15 s).
- **Zero-CMake 2-Second Kernel Lab** (`hipcc --genco` + `tools/vj_strict_gate.py`).
- **Hot-VRAM Unix Socket Harness** (`0.7 s/test` interleaved `base → cand → base` `.hsaco` hot-swaps with SHA256 parity + per-rank MRI).
- **64-Variant Python Autotuner** (`WAVES`, `TILE`, `UNROLL`, `SPLIT_K`, `SLC`, `PREFETCH`).

## Exit Gate
- `docs/MI50_GFX906_LAWBOOK.md`, `docs/VEGAJET_REUSE_MATRIX.md`, `VJ_PLAN_AUDIT_JSON`, and `tools/day0_bringup_kit/` committed cleanly.
- Existing DS4.1 `ds41-twin2` parity & `104.99 tok/s` Raw M=1 spine untouched.

---

## AMENDMENT A (Helium deep-research, 2026-12-18): exact extraction checklist

**Zero-diff, usable on day 0 for any model:**
- `VJ_PLAN_AUDIT_JSON`: already generic (`core/vm_plan_audit.hpp`, `cli/plan_audit.hpp`, `vm_engine.cpp:27695-27723`; `vegajet plan --model <pack> --tp N --audit-json out`).
- Hot-VRAM socket (`core/bench_socket.*`, `core/bench_strict_gate.hpp`, `cli/bench.cpp:273-333`, `fast_lab/vj_hot_client.py`): ~98% generic (only default arch string `bench_socket.hpp:61` and `cli/bench.cpp:344-346` DS41 MRI env).
- `fast_lab/autotune_hsaco.py`, `evald.py`, `resident_benchd.py`, `fast_compile_gate.py`, `vj_evo_search.py`: generic; only hardcoded `REPO`/`FAST_LAB` paths -> add `VJ_REPO`/`VJ_FAST_LAB` env overrides (~30 LOC). Per-model clones needed only for `build_twin2_pack.py`, `dump_real_layer_snapshot.py`, `run_twin2_smoke.sh`.
- BAR0 AGENT fence machinery is generic: `core/kfd_runtime.cpp:3089-3109,3258-3366`, `core/kfd_aql.hpp:111-265`, `vj_ds41_verify_seed.*`, `core/ds41_raw_zero_host.hpp`.

**Needed diffs (~200–240 LOC total):**
1. RawReplay M=1: `vm_engine.cpp:15990-15993` (`raw_ds41` gated on `is_ds41_plan`), `:16080-16161` (seed symbols), `:16900-16913` and `:26752-26766` (gate DS4.1 CSA/idx rewrites on `is_ds41_plan`), optional generic env alias `ds41_raw_fast_replay.hpp:18-20`.
2. Batched ZeroSeed: `vm_engine.cpp:11112-11116,11251-11257` bind seed kernels; `:20525-20648` already generic.
3. BAR0 AGENT traps: raw agent only works with `raw_fast_fences=true` (`stage_raw_prebaked`, `kfd_runtime.cpp:3263,3298`), not plain `submit_prebaked`; `VJ_AQL_VERIFY_BAR0_AGENT` not default (`ds41_defaults.hpp:36`); set `tl.bar0_uc` at `vm_engine.cpp:9810` only if every cross-agent pointer comes from `peer_buffers()` rx/flag; widen `:22694-22700` (`if (ds41_v)`).
4. `prefix_cache_12g` (~120 LOC): `prefix_cache_12g.hpp:45-60` add `Recurrent` kind + `replicated` flag; replace enum switches (`.cpp:19-133`) with `RowSliced` vs `AnchorSnapshot`.
   - **Correctness trap:** recurrent (GDN/GDP) state must restore ONLY the deepest anchor snapshot, never replay intermediate chunks; `evict_win` (`:274-281,334-337`) must not drop recurrent state independently; `restore()` (`:536-549`) must require a valid recurrent anchor.
   - TP sharding: `StateIO` read/write assume rank-0 single copy + `upload_many_same` (`vm_engine.cpp:15496-15527`, `dsts[8]` cap); add per-rank mode for sharded KV/GDN.
   - Hook `state_buf` (`vm_engine.cpp:4077-4090`, `recurrent_regions` already captured); remove `is_ds41_plan` gates at `:6209` and `:15415`.

**Execution order:** Hour 0 audit+socket+autotune (0 diff) -> Hour 1 env overrides -> Hours 2–3 RawReplay/ZeroSeed/bar0_uc -> Hours 3–5 prefix cache.

---

## AMENDMENT B (external technical audit, 2026-12-18 19:13) — provenance-tagged
Tags: **[VERIFY]** check before acting, **[RESEARCH]** unproven open-source claim.

### B1. Scope the sprint to 1.0 day and run it BEFORE Phase 2 and Plans 3–4
Hardened packer and descriptors are needed by Nano on hour 1; deferring them risks stalls there.

### B2. Descriptor coverage gaps in `VmModelDesc` (`core/vm_model_desc.hpp`) [VERIFY it exists under that name]
Beyond scalar DS4.1 dims, add small structs for: `ResidualStreamDesc` (streams 1|3|4; None|SinkhornMHC|ScalarWide|QwenHC), `MoeBlockDesc` (n_experts, top_k, router fn Softmax|SigmoidBias|SqrtSoftplus, latent_dim, activation SwiGLU|ClampedSqReLU|SiTUGLU, clamp, shortcut_parallel, **2-matrix vs 3-matrix experts**), `LinearAttnDesc` (GDN|KDA|GDP, householder_rank 1|3, conv_k, out_gate), `SparseAttnDesc` (GQA|MLA_DSA|CSA2|SparseMQA_NoPE|HCA, per-rank q-head shard, kv dtype, ikey dtype, topk, SWA window), `ExternalTableDesc` (Engram/PLE; HostTHP|NvmeOdirect; `madvise(MADV_HUGEPAGE)`; use `IORING_OP_READ`, NOT `READ_FIXED`, on ntfs3), `LoopDesc` (looped layers, ~30 LOC).

### B3. Packer hardening (`tools/vj_fp8_pack.cpp`) done once, up front [merge with Plan 3 A1 list]
- Sequential `pread()` instead of `mmap` for safetensors (external report: Nano 60,861 tensors 55 min via mmap vs ~95 s pread) [VERIFY on our reader].
- Energy-matched (s*, z*) refit + 6-point MSE clip for Sub4/Q3 (see Plan 1 B3), per-row FP32 prescale for MXFP4 UE8M0 exponent spread (reported up to 61 powers of 2 on Nano experts; exceeds FP16 range at g32) [VERIFY by scanning all expert scales before packing].
- BF16 `qscale_weight`-style tensors must never be used as multipliers.
- Role bans: LmHead, Router, SharedExpert, Embed, Dense never sub-4-bit.

### B4. Speculation infrastructure to generalize [RESEARCH, each with a measured A/B gate]
- **Variable-length verify (DeepInfer `MTP_VARLEN` idea):** choose draft length K per step by expected throughput (1 + sum prod p_i)/t_verify(M). Motivation: fixed K=3 reported slower than K=1–2 on several stacks, and Qwen4 M=2->5 verify jumped 12.1->19.8 ms from expert-union growth.
- **SlimSpec-style low-rank draft head** (arXiv:2605.10453): factorize draft LM head V x d into (V x r)(r x d), r=128–256, full vocab retained. Replaces lossy local 32K shortlist; matters most for Nano's 262,144 vocab.
- **SuffixPool/SuffixGovernor** (arXiv:2411.04975): cross-request global suffix ring + prose guard; default-on cascade.
- **Shared prefix cache under DP=3:** per-process caches triple RAM use; back `prefix_cache_12g` with shared `shm`/mmap (LMCache MP pattern) inside the same 12 GiB cap.

### B5. Add to the LAWBOOK
- LDS cliff: crossing ~12.0 KB -> 16.1 KB per WG caused occupancy loss (+2.5 ms/step measured on Ling verify) [OURS, verify number in ledger].
- Rank-1-light shard ratio 3:2:3 (DS4.1 24/16/24; Nano GDP 9/6/9, DSA 6/4/6).
- ROCm/PyTorch matrix for gfx906 (see Plan 1 B5).
- q8_0 KV sparse-skip rule: audit decode flatness at 64K–256K (llama.cpp-mi50 fix reported 13.3->44.1 tok/s at 256K).

---

## VERIFICATION RESULTS for Amendment B (19:15, read-only)
- **"mmap stall" claim does NOT apply to us:** `core/safetensors_reader.cpp` already uses `pread` (lines 230, 243, 389), no mmap. Drop that item from B3 (re-check only that reads are large/sequential on the ntfs3 $MNT/d path).
- **`core/vm_model_desc.hpp` does not exist.** Closest are `core/model_desc_from_source.{hpp,cpp}` and `VmModelDesc` is referenced by plans; locate the actual descriptor struct (`grep -rn "struct VmModelDesc" core` returned nothing) before extending. Likely descriptor work happens in the plan/lowering layer (`vm_lower_*`, `vmplan::`), so the new Desc structs need a home decision first.
- Everything else in B2/B4/B5 stays [VERIFY]/[RESEARCH].
