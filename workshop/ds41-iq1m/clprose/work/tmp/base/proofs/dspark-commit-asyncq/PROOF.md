# Proof: `dspark-commit-asyncq` — active-row ring build, one upload, async 3-card launch

Draft path (no sealed RAM draft term, UPDATE 46): no RAM model claim; arithmetic below.

## Measured baseline (MEASURED)
- draft2 `MEASURED SPEC draft cost`: 22 drafts, enqueue 171 us, wait 2385 us; commit 1166 us/call over 29 calls (prompt included). Source `cldraft/work/cards/draft2.log`.
- draft3 prose1: 43 drafts, enqueue 272 us, wait 2442 us, commit 1025 us/call (48 calls); code1 commit 1623 us/call (29 calls). Source `cldraft/work/cards/draft3.log`.
- ring-probe one-card 5-row batch: main_proj 334.1 + rms 15.0 + 3*(wkv 27.8 + kv_nr 9.9 + ring_put 7.5) = 485.0 us; source `dspark/work/cards/ring-probe-2.log`.
- body 3 cards 1.782 ms (tp3-split-7); joined draft wait 2.385 ms leaves ~603 us head (dshead handover).

## Arithmetic of the change
1. `Tp3Body::commit` runs the ring build on all 3 cards **replicated**, and each card's ring
   kernels were left pending in commit; the next `body.run` anchor upload submitted/waited
   each rank serially through `upload_to_vram` (dispatch_sync), flushing differently ordered
   work. New commit: enqueue per rank, one `upload_to_vram` of `[n active tap rows][5 pos
   words]`, then `submit_batch` on all 3 ranks without waiting. Ring work starts on all ranks
   concurrently; `body.run`'s first upload waits max one ring batch, not 3 serial waits.
   Per-commit upload drops from 5*15360*4 + 20 bytes x2 calls to n*15360*4 + 20 bytes x1 call.
2. `vj_dspark_fp8_gemv/gemv2` fixed 5-query loops now select compile-time Q = 1..5
   (`fp8_gemv_fixed<R,Q>`) from `a.queries`; only Q active x rows are loaded and Q accumulators
   are reduced. For n = keep rows (padded only to Q<=5), work and x traffic scale as n/5.
   Weight HBM floor unchanged: main_proj 78,643,200 B / 840 GB/s = 93.6 us; wkv per layer
   2,621,440 B / 840 = 3.1 us; rms/kv_nr/ring_put latency remain ~15/9.9/7.5 us.
   Baseline ring-probe 5-row batch 485 us, where main_proj 334 us is 78 MB weights + 5-query
   x/ALU. At keep n=1..4 main_proj and wkv drop toward weight-read + n/5 of the variable part.
3. Expected commit call: old 1166 us (measured) -> target <= 490 us (coordinator 0.49 ms),
   saving >= 676 us per committed step. Claim uses the 0.49 ms ring-probe budget; arithmetic
   only, pending card measurement.

## Gates / CPU
- strict gate: 2 kernels, gemv 39 VGPR/30 SGPR/1344 B LDS/0 spills/12664 B text; gemv2
  24/30/1344/0/8512; module text 21312 B < 24576 B; PASS.
- compiler gate `proofs/dspark-commit-asyncq/compiler.json` (max_v_mul_lo_u32 raised 1->2 for
  the static active-Q dispatch; no dequant-loop multiply): VERIFIED_1TO1.
- CPU parity `work/cpu_commit.log`: E4M3/E8M0 reference 8.2e-8..8.35e-8 relL2; active-Q Q=1..4
  rows bit-identical to 5-query kernel, inactive rows untouched; PASS.
- mock-device pointer audit `body_audit` checks=3282 bad=0; `body_card` AUDIT_NO_COMPARE checks
  46263 bad=0 (includes commit async launches and active-Q extents).
- Q4 wo_a pack quantization remains bit-exact on all 9 layer/rank slices (`work/check_quant_all`).

## Refuted if
- committed-run measurement shows commit call > 0.7 ms or total draft wait+enqueue+commit not
  reduced vs 3.72 ms draft2 baseline; or any token mismatch vs CPU reference / draft3 exactness;
  or gates fail.

## CORRECTION 2026-12-25 02:16 (card bundle_mega6_1 / rr_skip_mega6_v2)
The async return claim above is REFUTED by the KFD device API: Device::submit_batch arms
completion_sig; upload_to_vram is dispatch_sync and prepare_batch rejects a new batch while
completion_sig != 0. Returning from commit with an outstanding batch makes both the next
keep>5 chunk upload and the next body.run anchor upload fail ("rank N cannot rearm an
outstanding batch signal"). commit_build_ring now submits all three ranks then wait_idle
all before reusing ring_taps or returning. The active-row Q scaling remains; its gain is
not yet measured separately from synchronous ring build (draft3 1025 us included old
synchronous 5-row builder). Card bundle_mega6_1 failed at prompt step 0 before any draft.
