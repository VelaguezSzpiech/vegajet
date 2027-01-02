# onelayer NOTES (2026-12-25 10:02)

## Current state
- **Cards closed under `gpuq: closed: HOLD: safety latch` (UPDATE 139: restart postponed, submit nothing)**. Did not touch gpuq or submit card jobs.
- **Repo**: `/srv/dev/projects/ds41-iq1m/onelayer/src`, branch `iq1m/onelayer`, **CLEAN**, HEAD = **`bd1b8c0d`** (`gate/merge_gate.py 3f32ebb0..bd1b8c0d` **PASS**).
- **Loop state**: **Cycle 8, next step: `CARD`** (`PROVE` + `CPU` recorded for `onelayer-m1-bundle`, 221 us credited by `lessons.credit`).
- **Build**: `onelayer/work/b/o10/iq` (commit `bd1b8c0d`, clean diff), modules `onelayer/work/mod/o7` (118 files, SHA256SUMS verified). Both `intertok.sh` and `bundle.sh` point to `b/o10` and pass `--dry` + `preflight.py` at `pos=16` and `pos=1200`.

## Delivered in Round 5 (Coordinator 09:40 M=1 bundle + cold-code ownership)
- Proof `5aa9a145` (`proofs/onelayer-m1-bundle/`): Iron Rule **PROVED** (`8743.77 -> 8522.91 us`, **220.86 us** formally credited in gate: OB-fused-pub `124.0 us` + new_win batch `58.9 us` + official `irongate/sim` `8a40d2d72d96` UPDATE 135 `fetch=545->100` on `idx_select_m6@1` `15.264->11.594 us` = `23.68 us` and `p2p_wait_m6@1` `5.644->2.806 us` = `14.28 us`). Note: `state_prepare` (40/step, ~100 us) & `compress_ikey/kv` (~6 us) are prefetched at runtime too, giving ~320-360 us expected runtime gain, but official `emu.cpp` stops with `rc=70` on `v_cmp_class_f64_e32` (reported in `main/work/INBOX.md`).
- Implementation `bd1b8c0d` (`Proof: onelayer-m1-bundle`):
  - Widened `flowsw` to `uint64_t` (keeping `kInterTok` bit 30 untouched) and `0x%llx` opt prints in `tools/iq_prefill_decode.cpp`.
  - **Bit 31 `obpub` (`VJ_FLOW_OB_PUB`)**: Rank 1/2 Attention OB fused P2P epoch publish via `vj_ds41_iq1m_dense_q5k_row1_pub_f32` (deletes 80 standalone `p2p_pub_m6` launches; fail-closed if missing).
  - **Bit 32 `newwin` (`VJ_FLOW_NEWWIN_BATCH`)**: decoupled 40-layer contiguous Rank 0 VRAM `new_win` array + single batched end-of-step D2H copy in `flow_m6_finish` and `finish_in_chain` (`collapse`-safe; deletes 39 per-layer `kfd_memcpy_u32` launches).
  - **Bit 33 `codepack` (`VJ_FLOW_CODE_PACK`)**: ported `core/kfd_code_pack.hpp` + `Device::pack_loaded_code` packing active decode kernels consecutively into ONE executable VRAM BO per card (sourcing `@vram` twins when present so PC-relative `.rodata` stays in VRAM) with single-target L2 prefetch tails on exact 1-WG serial predecessors:
    - Rank 0 (35 kernels, 152 KiB, 5 tails): `mixpair_qa -> state_prepare` (40/40), `dense_q8_0_m6_f32 -> state_prepare`, `wave_score_mx4_q4_m6 -> idx_select_m6` (8/8), `bf16_m6 -> compress_ikey_m6` (1/1), `bf16_multi_m6 -> compress_kv_m6` (4/8).
    - Ranks 1 & 2 (21 kernels, 92 KiB, 2 tails): `dense_q5k_row1_pub_f32 -> p2p_wait_m6` (40/40), `gtt_pub_m6 -> p2p_wait_m6` (39/42).
  - Active announcements: `[obpub] active=1`, `[newwin] active=1`, `[codepack] active=1`, and `[m1bundle] active=1 obpub=1 newwin=1 codepack=1` when all three are on.
- CPU verifications (ALL PASS):
  - `tests/test_ds41_code_pack.py` (LLVM-objdump oracle): all 35 Rank-0 + 21 Peer real `.hsaco` kernels verified instruction-for-instruction, 10+10 `s_getpc_b64` `.rodata` VAs exact for both `base >` and `< old_va`, all 384+128 tail loads strictly inside packed BO and covering every 64 B line of every target, 5/5 negative tests refused (`PASS code_pack=1`).
  - `onelayer/work/cpu_m1_bundle.log` via official `irongate/sim` (`8a40d2d72d96`): `PASS real=1 bitEq=1 relL2=0.00e+00 ob_pub_bd=0 epochs_reset=2 flowsw64=1 newwin_bounds=1` on real Layer 0 GGUF `blk.0.attn_output_b.weight`.
  - `test_iq_flow_m6`, `test_iq_p2p_chain_m6`, `test_iq_begin_fast_m6`, `VEGAJET_CPU_ONLY` compile of `kfd_runtime.cpp`, `bundle.sh --cpu 16/1200`, `intertok.sh --cpu 16/1200` ALL PASS.

## Immediate next steps when cards reopen
1. **First** (Coordinator 09:40 & UPDATE 137): submit `intertok_both2`:
   `VJ_DESC="Checks whether 40-WG commit_ring_m6 folded into lm_head cuts inter-token pause over 32 consecutive M=1 tokens at 16 and 1200" bash /srv/dev/projects/ds41-iq1m/onelayer/work/intertok.sh intertok_both2 16,1200`
2. **Second**: submit `bundle_m1_both1` (5 alternating arms in one load: base, `+obpub`, `+newwin`, `+codepack`, `+obpub+newwin+codepack`):
   `VJ_DESC="Checks whether OB fused publish, batched new_win D2H, and 1-WG L2 codepack speed up M=1 decode at 16 and 1200 bit-identically" bash /srv/dev/projects/ds41-iq1m/onelayer/work/bundle.sh bundle_m1_both1 16,1200`
3. Record measured results in `proofs/*/PROOF.md` + `TRIALS.md`, run `loop.py onelayer CARD` + `LEARN`, hand proven switches to `clmega`.
