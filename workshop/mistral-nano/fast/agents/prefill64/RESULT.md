# M=64 Prefill Static Safety Audit Result (`nano-fast`)

- **Verdict**: **UNSUPPORTED AND UNSAFE** on the current `nano-fast` source (`P=/srv/dev/projects/m5n-fast`) and prebuilt `.co` binaries (`B=/srv/dev-bulk/builds/m5n/fast/{arena-q8,bench-j2}`). No source edits, no compiles, and no GPU runs were performed (`VJ_ALLOW_GPU=0`).

## Deliverables & Verification Logs
- Detailed audit report: `/srv/dev-bulk/builds/m5n/fast/agents/prefill64/AUDIT_M64.md`
- ELF kernel metadata log (`llvm-readelf --notes` across 21 prefill/shared `.co` targets in `bench-j2`, 19 present + 2 missing in `arena-q8`): `/srv/dev-bulk/builds/m5n/fast/agents/prefill64/co_metadata_m64.log`
- Strict gate & ISA audit log (`vj_strict_gate.py --max-vgpr 40 --skip-manifest --audit` and enforce mode `--max-vgpr 40 --skip-manifest`): `/srv/dev-bulk/builds/m5n/fast/agents/prefill64/strict_gate_m64_audit.log`
- Polling check (`poll_check.py` on `B/bench-j2/long20_*.co`): `/srv/dev-bulk/builds/m5n/fast/agents/prefill64/poll_check_m64.log` -> `19 polls, 0 bad`

## Summary of Actual Hard Blockers (`M=64` vs `M=32`)
1. **Peer BAR0 OOB & Cross-Bank Flag Corruption**: `vj_m5n_ar_rsag_writemix_q8` (`P/ops/kernels/m5n/vj_m5n_ar_prefill.hip:506,515,526,527,554,555`) indexes `s.ar_flags` (`kPArMaxTiles = 32`, `24,576 B` at `P/tools/m5n/vj_m5n_engine.cpp:934`) directly by token index `t = 0..63`, corrupting neighbor `(bank, sender)` flags at `t >= 32` and overflowing past peer `ar_flags` at `bank = 3, sender/owner = 2`.
2. **Host Stack & Kernel Kernarg OOB**: `EmbedBatchKA::toks[kMaxPrefillChunk]` (`P/ops/kernels/m5n/vj_m5n_gemm_q8_abi.hpp:51-58`) holds only `60` tokens; `M=64` writes `eb.toks[60..63]` out of bounds on host (`vj_m5n_engine.cpp:3313`) and reads out of bounds in `vj_m5n_embed_batch` (`vj_m5n_prefill_glue.hip:15`).
3. **Packed Strip GEMM Hard Abort (`mt > 1`) & Matched `n32` Split**: `gemm_q8` (`vj_m5n_engine.cpp:1472`) dies on `w.packed && mt > 1` (`mt = 2` for `M = 33..64`), blocking every packed trunk projection. Under `M5N_MATCH_N32BANK=1` (`B/build`, `build_engine.sh:34-44`), `long20_pr32.co` and `long20_prwide.co` omit `_l2` variants (`co_metadata_m64.log:4-11`) while `vj_m5n_gemm_q8.co` is built from commit `f2bb092f` (without `n32` `0x80000000u` flag support).
4. **Compile `static_assert`, CLI Hard Gates & Silent Cache Bypass**:
   - `P/tools/m5n/m5n_cache_engine.inc:5` asserts `vm::kCacheChunk == kMaxChunk` (`kCacheChunk = 32` in `m5n_prompt_cache.hpp:18`).
   - `vj_m5n_engine.cpp:410, 4324, 4332, 4377, 4381` reject any `chunk != 32` (`--serve` / `--lanes 4`), and `4627, 4724, 4772, 4883, 4984` plus `m5n_fast_{checkpoint,bench,offline}.inc` hardcode `32`.
   - `vj_m5n_engine.cpp:3651-3652` silently disable `PromptCache` (`keep`) and `ResidentPrefix` (`local`) if `chunk != kCacheChunk`.
5. **`record_argmax` / `fast_rows()` Row Cap (`30`)**: `vj_m5n_engine.cpp:2409` dies if multi-row logits exceed `kLaneMaxRows = 30` (plus fixed `131,072 B` `saved` allocation in `#ifdef M5N_TAGS` at `1683`).
6. **AR Prefill Envelope**: `kPArCapElems = 230,400` (`vj_m5n_ar_prefill_abi.hpp:13-17`) fits split-phase `u_mix` (`196,608`) and `u_lat` (`49,152`) separately, but overflows a combined `64 * 3840 = 245,760` payload.
7. **VRAM Footprint Delta**: Raising `cap = 32 -> 64` increases `C`-scaled scratch from `182,232,832 B (173.791 MiB)` to `364,463,360 B (347.579 MiB)` (`+182,230,528 B / +173.789 MiB` per rank, dominated by `s.score` `+130.062 MiB/rank` under `M5N_RADIX` at `ctx_rows = 1,048,576`).

## Compiler / Gate Status (`<= 40` VGPR, Zero Spills)
- **Zero spills**: All audited `.co` kernels have `priv=0 vspill=0 sspill=0 wf=64` (`co_metadata_m64.log`).
- **`<= 40` VGPR gate failures (`strict_gate_m64_audit.log:411-691`)**:
  - 14 active prefill kernels fail (`44..48` VGPRs): `pr32` (`32x32`, `_crelu2_q8`, `_splitq8`, `_sk` = 48), `prwide` (`wide`, `wide_sk` = 48), `router_gemm_wide` (45), `ar_recv_writemix_q8` (45), `ar_rsag_writemix_q8` (47, also `sgpr=100`, `lds=30772`), `xpup` `moe_up_{p01_push,b2}` (47), `xpdn` `moe_down_{p01,b2}` (47, 44) (plus non-`xpup`/non-`pr32` fallback kernels at 46–47 VGPR).
  - 5 shared/selector `.co` kernels also exceed 40 (`stacked_select`=42, `packed_score_fine`=48, `full_chunk`=41, `ar_mix`=48, `write_mix`=47).
  - `build_engine.sh:42-61` skips `vj_strict_gate.py` in loop 1 and checks `--max-vgpr 48` (not `40`) in loops 2–3.
