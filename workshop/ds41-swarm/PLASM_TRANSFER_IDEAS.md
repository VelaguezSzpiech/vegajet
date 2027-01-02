# Plasm -> VegaJet (gfx906 MI50) legal transfer ideas

Source: `/srv/dev-bulk/ref/plasm` (read-only audit; no builds, no GPU). Scope: Wave64, 64 KB LDS,
`v_dot8_i32_i4`, no WMMA/MFMA/Wave32/permlane16/32. Target: `tools/vj_strict_gate.py` and DS4.1-1214 gfx906 kernels.

## 1. Static `s_wait_*` / register-hazard checks missing from `amdgpu.py` -> add to `tools/vj_strict_gate.py`
`amdgpu.py` only wraps bare code in an ELF and asks `llvm-objdump` for invalid lines plus `s_endpgm`
(and its strict path is gfx1250-only: LDS<=320 KiB, entry align, Wave32, pre-GFX12 `s_waitcnt` ban).
`vj_strict_gate.py` checks metadata/source/deny-ISA but has no disassembly dataflow or memory-wait pass.
Worth adding (gfx906 ELF flag/mcpu `gfx906`; LDS<=64 KiB, wavefront_size==64, no Wave32 bit):
- **Terminal drain:** flag `s_endpgm` reachable with outstanding `buffer_load/global_load/flat_load`,
  `ds_read/ds_write/ds_permute`, or `s_load/s_buffer_load`; require `s_waitcnt vmcnt(0)` and `lgkmcnt(0)`
  on every exit path (also before `s_barrier` when a cross-wave LDS handoff follows).
- **Load-use scan:** linear disasm tracker of destination registers for VMEM (`buffer/global/flat` ->
  VGPR tuple widths 1/2/4, even-aligned), LDS/DS (`ds_read/bpermute/permute` -> VGPR, `lgkmcnt`), and
  scalar loads (`s_load/s_buffer_load` -> SGPR pair/quad, `lgkmcnt`). Fail if any consumer reads a pending
  dest before a covering wait. Accept only count-0 waits for these queues (gfx906 mixes queues; `vj_strict_gate`
  already bans manual `vmcnt(>0)` inline asm, extend the same rule to disasm consumers).
- **LDS cross-wave barrier:** overlapping `ds_write` -> `ds_read/ds_bpermute` within a kernel requires
  `s_waitcnt lgkmcnt(0)` + `s_barrier` between them when producer/consumer can be different waves.
- **Non-interlocked pipeline hazards (Plasm `C4_HAZ_*` table; enforce conservatively, verify each on gfx906):**
  transcendental (`v_exp/log/rcp/rsq/sqrt/sin/cos`) result consumed by VALU too soon; `v_readlane`/
  `v_readfirstlane`/`v_writelane` fed by a fresh VALU/SGPR lane-select; DPP/`ds_swizzle` consuming a
  fresh VALU result; VALU->SGPR/VCC used as VMEM/SMEM address or exec mask (`s_and_saveexec`) too soon;
  VMEM store >8 B whose source VGPRs are overwritten before store completion; `v_dot8_i32_i4` result
  consumed by non-dot VALU/next dot without the required spacing.
- **Register/encoding invariants:** even VGPR start for dwordx2/x4 and ds b64/b128, even SGPR pairs for
  64-bit VCC/EXEC/kernarg, no GPR-indexed VALU (`s_set_gpr_idx_on` flush), `s_memtime`/`s_memrealtime`
  read spacing, and no SGPR/VGPR count overflow vs the 40-VGPR/6-wave budget.
- **Sizing hint:** add a per-kernel `wait_hazards` column to `parse_disasm_text`/`evaluate_kernel_errors`
  so failures print instruction index + reg/queue, matching Plasm Gate 1 diagnostics.

## 2. `gfx950` AQL `/dev/kfd` + Block Verification + `<1 ms` `kernel_object` hot-swap on `gfx906`
- **AQL transport (`arch/gfx950/runtime/kfd.asm`, `kfd_consts.inc`):** raw `/dev/kfd` + topology node
  properties, ROCr `amd_queue_t` with `IS_PTR64`, 256 MiB ring (4M 64-B packets, no wrap), packet
  fields `+0x04` workgroup sizes, `+0x0C` grid, `+0x18` private size 0, `+0x1C` LDS bytes, `+0x20`
  `kernel_object`, `+0x28` kernarg VA, header written **last** after `sfence`, doorbell batched every
  16 packets, read/write dispatch IDs, completion signal + `s_memrealtime`/prof timestamps, HDP MMIO
  remap flush+readback before doorbell for VRAM kernargs, executable VRAM BO (`KFD_MEM_EXECUTABLE |
  VRAM | NO_SUBSTITUTE`) with 64 KiB kernel slots. Legal on gfx906: same ROCr queue/AQL packet layout
  and CP semantics for GFX9; only target-version/property strings and kernel descriptor fields change
  (wave64, RSRC1/2, LDS<=64 KiB, gfx906 ELF).
- **`<1 ms` hot-swap:** keep Plasm's `KSlot {active_ptr, golden_ptr, staging_ptr, rsrc1, rsrc2,
  generation, abi_sig}`. Assemble/stage a candidate in a fresh executable BO+VA, run Section-1 gate,
  write its 256-B descriptor (entry, RSRC1/2, wave64, LDS), then patch only the **next** 64-B AQL
  packet's `kernel_object` (`+0x20`) before ringing the doorbell; flip `active_ptr` atomically at a
  token boundary. Rotating VA/BO avoids stale SQ I-cache; reusing one VA requires an explicit I-cache
  invalidate (`s_icache_inv`/queue-level) + wait. Keep `golden_ptr` for parity and instant rollback.
- **GPU-resident patch:** Plasm's `k_kapatch` probe writes a value from dispatch N into dispatch N+1's
  kernarg using `global_store_dword` + AQL release/acquire fences, all back-to-back in one ring. On
  gfx906 the same pattern works for kernarg or `kernel_object` patching (zero host roundtrip per token);
  keep `s_waitcnt vmcnt(0)` and agent-scope fence before `s_endpgm`, and never patch a packet already
  consumed by the CP.
- **Block Verification (`kernels/k_sample_bv_v2.asm`, Sun et al. ICLR 2025 Alg. 2):** exact lossless
  block verify/rescue sampler, single launch, self-resetting VRAM scratch (zero once, last arriver
  resets counter + publishes epoch), arrival via `global_atomic_add_u32`, timeout/status word,
  4-wave parallel chunk scan, bitonic top-K, DPP prefix sums. Legal gfx906 translation: 2 wave64/WG or
  4 waves at block 256 with LDS <= 64 KiB (Plasm uses 33.8 KiB), `global_atomic_add_u32` + plain epoch
  store after `__threadfence` (no 64-bit CAS/swap needed), `ds_swizzle/ds_bpermute` + DPP instead of
  `v_permlane16/32_swap` (not on gfx906), avoid `s_set_gpr_idx_on`, and keep scratch-only VRAM pointers
  so a bad candidate cannot touch live weights/KV.

## 3. Fused Split-HC vs our `vj_ds41_hc_fused` / `vj_ds41_hc_boundary_fused` / `vj_ds41_hc_attn_boundary_fused`
- **What Plasm built (`notes/perf_hc2.md`, `k_hc_dn_b4.asm`, `k_hc_up_mix2_b4.asm`):** split-K by
  4 streams; workgroup `(tok, c, g)` owns one 2048-element norm group (256 threads), Phase A does
  combine+norm+Q8_1 and keeps Q8_1 **in LDS** (single reader), Phase B does 4 rows/wave dots and writes
  `P[c][tok][row]`; `W_down` loads are issued last so Phase A hides HBM latency; `ACT_HC_RES_NEW`
  avoids in-place race among the 16 WGs of one stream; second kernel `HC_UP_MIX2_B4` folds
  `(P0+P1)+(P2+P3)`, uses `c`-on-lanes mapping so each `W_up` block is loaded once for 4 tokens, and
  absorbs res copy-back/inject. Result: 3->2 dispatches, bit-identical outputs, ~1232->954 us/step.
  Plasm also has a single-dispatch `k_hc_fused_bf16` (256 WGs, 2-level SC1 grid barrier) but its own
  note says merging DN+UP needs a grid barrier ~2.2 us/256 WG and nets at most ~1 us/mix -> not built.
- **Compare to our kernels:** our `vj_ds41_hc_pre_fused` + `vj_ds41_hc_post_ar_fused` (the `hc_fused`
  sites) and the single-launch `hc_boundary_fused` / `hc_attn_boundary_fused` already fuse TP=3 BAR0
  AllReduce + hc_post + next hc_pre across one grid barrier (25-59 WGs), which Plasm's single-GPU split
  path does not do. Our barrier is cheaper than Plasm's 256-WG 2.2 us estimate, so keep single-launch
  at boundaries where BAR0 AR + H update + hc_pre would otherwise need 2-3 dispatches.
- **Transferable pieces:** (a) keep Q8_1/activation images in LDS whenever there is one reader;
  (b) issue weight loads (wo_b/W_down/W_up) after the residual/norm phase's loads to hide latency;
  (c) use a separate `ACT_HC_RES_NEW`/double buffer when multiple WGs read the old residual and one
  writes the new one; (d) fold copy-back/inject into the already-running second phase instead of a third
  kernel; (e) use a fixed balanced reduction order `(P0+P1)+(P2+P3)` and canonical two-deep b128 tree
  for bit parity; (f) copy Plasm's `c`-on-lanes token mapping to avoid repeated W_up/W_down loads.
  Do **not** copy 124-128 VGPR mappings (gfx906 gate is <=40 VGPR/6 waves), 160 KiB LDS assumptions,
  permlane swaps, or SC1 multi-XCC atomics; use our BAR0/system-fence path and 64 KiB LDS budget.

## 4. 2-bit Draft LM Head spec mapped to DS4.1-1214
- **Plasm reference:** `k_head_screen_2bit_b8.asm` / `b16` (RDNA4, WMMA skipped) is a 2-bit LM-head
  screen over chunk-transposed 128-row chunks (`scales[128]` + `codes_lo/hi`), 1 lane per row, x
  broadcast in SGPR/LDS, DP4A, B=8 tokens share one weight pass, partial `(val, idx)` per chunk, then
  exact top-K verify on the shortlist. Transfer only the layout/screen pattern, not RDNA4 NASM/WMMA.
- **DS4.1-1214 geometry/format:** vocab 129,280, hidden K=5120; 3-way balanced row shards
  **45248 / 38784 / 45248** (row0 = 0 / 45248 / 84032). Weights use existing **VJ_Q2_DOT8**
  (`docs/specs/VJQ_SUB4.md`): 32 weights = two u32 code words (bit-plane packed two 2-bit fields per
  nibble), metadata one `{fp16 scale, fp16 zero}` word per 64 weights, affine decode
  `scale*(code-zero)`, 16-B trailing guard per shard. Activations use Dot8 Sub4Activation: packed
  signed int4 codes + `float2{scale, scale*sum(codes)}` per 32 columns. Zero-LUT inner dot =
  4x `v_dot8_i32_i4` per 32-weight block and `w_scale*(x_scale*dot - w_zero*x_scale_sum)` epilogue.
- **Kernel spec:** one chunk = 64 rows (1 Wave64, 1 lane = 1 row) x 64 cols = one group64:
  256 B metadata + 1024 B codes = 1280 B/group; 80 groups = 102,400 B/chunk; chunks per rank
  707 / 606 / 707 (total 2020). Launch block 64, grid = rank chunks; each chunk streams its 80 groups,
  stages x_q8/Sub4Activation for the B<=8 draft tokens in LDS (or SGPR broadcast, zero VMEM for x),
  reads W once and accumulates 8 token dot products in VGPRs; keep <=40 VGPR / 0 spill / <24576 B text,
  no flat ops, LDS <=64 KiB, `s_waitcnt vmcnt(0)+lgkmcnt(0)` per Section 1. Store per-token partial
  winners or top-K rows; optional Plasm-style exact re-score on target head if Q2 screen drift matters.
- **8-byte BAR0 Tropical Argmax (exact):** pack one u64 per token: hi32 = order-preserving float key
  (NaN -> -inf key, -0 == +0), lo32 = `~global_vocab_id` so integer max = (max value, lowest global id).
  Each rank locally folds only its shard (45248/38784/45248) with seed `{-inf, row0}`, selects its
  work-group winner via scratch grid barrier + `head_wins/head_merge` semantics, then rank 0 publishes
  each token's 8-byte pair into peer BAR0 mailbox banks `[epoch&1][tp_n]` and waits wrap-safely for all
  peers (timeout/status word). Fold pairs in fixed rank order 0,1,2 (not atomically) for deterministic
  ties; final `global_id` is the winning token, value kept in `IoBlock::reserved[11]`. This is the same
  ABI as `vj_ds41_head.hip` / `vj_dspark_common.h`, so head and draft head share the mailboxes and
  timeout path; B tokens can use B mailbox slots or B sequential epochs.

## Explicitly SKIP (not transferable / out of scope)
- RDNA4 `gfx1201` NASM emitters/ISA tables (`uasm_gfx12`, `rdna4_gfx12.inc`, Wave32 kernels, VOPD/WMMA).
- `gfx950` WMMA/MFMA, permlane16/32 swaps, 160 KiB LDS, 124-128 VGPR mappings, multi-XCC SC1 patterns.
- CPU drafters (`uasm_x86`, Zen 5 AVX-512/VNNI, DFlash2 CPU walk) and all `baremetal/` UEFI/PM4 code.
- FWHT/EXL3 trellis dequant, EXL3 codebooks, and `k_head_verify_exl3_k8` (we use VJ_Q2/Q4/Q8 formats).
