# READY decode3: cut4 (2026-12-26) — cut3 spill fixed, modules pass engine loader gates

## Exact command (coordinator only)
```
bash /srv/dev/projects/hy41-flash/decode3/work/cut-run.sh cut4
```
Runs `card.sh -m exact -c 0,1,2 -t 180 cut4` from `decode3/work` (log `decode3/work/cards/cut4.log`, power log `decode3/work/cards/cut4-power.txt`) with engine `/srv/dev-bulk/builds/hy41/decode3/cut2/hy41_engine` (sha256 `e1aace6203b9793bcc8725e909f1fb5c78072cb5723b155812e2b86b1af1ae4a`), replay sha256 `d8a948f3abfad0d49e26036da2bd1a897566aaf3062710f7b556bf6a65426a4c`, modules `/srv/dev-bulk/builds/hy41/decode3/cut2/mod` (SHA256SUMS checked), fresh quality reference in `/srv/dev-bulk/builds/hy41/decode3/cut2/qref-cut4/`.
(Note: `cut-w4-run.sh` still reads `qref-cut2`; for a held-out W4 gate against this run point its QREF at `qref-cut4` first.)

## What changed after cut3 (refused before launch)
- Root cause: the 16-iteration `UN`-unrolled cut gate loops inside the two `VJ_HY_CUT` weight blocks in `ops/kernels/vj_hy41_split_last.hip` pushed scalar allocation over 100 SGPRs, so gfx9 spilled 18 SGPRs into VGPR lanes (`vj_hy41_split_last_t_cut` metadata `sgpr_spill_count=18`). Release kernels were not affected.
- Fix (cut code only, `VJ_HY_CUT` blocks): replaced `UN for` with `#pragma nounroll` for the `pmax` and kept-weight loops in `choice192` and `choose_fast`. Arithmetic/order is unchanged (same sum/order, no FP change), only unrolling of the cold gate loops is disabled. Release (non-cut) source paths are untouched; rebuilt mod changed only the two cut split_last objects and all release module hashes are byte-identical to before.
- Also fixed `tools/hy41_ffn_build.sh` for `vj_hy41_split_last_cut`: it was built with `-DVJ_HY_FLAT`, so it emitted a duplicate `vj_hy41_split_last_t_cut` kernel instead of `vj_hy41_split_last_cut`; now non-flat default VGPR=40.
- Metadata (`llvm-readelf --notes`, all 11 `*_cut` kernels): `sgpr_spill_count=0`, `vgpr_spill_count=0`, `private_segment_fixed_size=0`.
  - `vj_hy41_split_last_cut`: sgpr 82, vgpr 39 (release plain 39), group 3472 B.
  - `vj_hy41_split_last_t_cut`: sgpr 80, vgpr 47 (release t 47), group 3840 B.
  - `vj_hy41_gu_s64_sl_*_cut`: vgpr 29..35; `vj_hy41_down_sl_*_cut`: vgpr 29.
  - sha256: split_last_cut `4afcb09384b4153012eddfd030c4de8080ef56d3c42e53bcfed944f155dd7faf`; split_last_t_cut `aa18df0f834e781c3ed6e3351e7edd41e6ec3d9b35e95cd45cc0dfa56efe5677`.
- Release module check: `vj_hy41_split_last.hsaco` `feaca3bd...`, `vj_hy41_split_last_t.hsaco` `17fc315c...`, `vj_hy41_gu_s64_sl_23.hsaco` `bc732432...` unchanged; only the 2 changed modules in SHA256SUMS are the two split_last cut modules.

## CPU proof (`decode3/work/cut3-exact-proof.log`)
- Exact arm vs release 1e9e7784 replay, case `klen:en.i32:2`: LAUNCH_LOG byte-identical on all 3 cards, 16040 launches/card (`cmp`).
- JUNK=1 ARG_CHECK=1: address check 1428 launches PASS; 48120 launches, 405078 address args, 0 outside buffers; `CHECK JUNK card 0/1/2`: 115055 args looked at, 0 downloads of junk.
- Choice simulator `d6476e8ccf61`: kmax=0 and kmax=16 0 diffs vs release; kmax=10 and m95/r20/kmin4/kmax10: 10 nonzero weights, sum 3.998000, ids equal, only wt/slots differ.
- Cut-arm CPU replay (exact + cutx16 + cutx10 + cutm95r20x10, `klen:en.i32:1`): rc=0, 42 kernels used, 0 argument-size mismatches, address check 5712 launches PASS, BITS hash identical across arms.
- Engine loader gates: because the replay stand-in's `load_hsaco` does **not** run the runtime preflight (missed last proof), ran the runtime's own checks without cards on all 189 `cut2/mod/*.hsaco`: `gate::validate_load_no_spill` PASS and `gate::check_code_object_file` (same `gate::evaluate` as `Device::load_hsaco_staged`: manifest entry, 0 B private, 0 SGPR/VGPR spills, VGPR class limit, code size) PASS; SHA256SUMS manifest check PASS; all 430 kernels have manifest entries; generated `cmake/generated/hsaco_gates.inc` contains the 11 cut entries.

## Run plan / pass-fail
Same 4-arm sweep and gates as the cut2 plan below (exact A0, `@cutx16` sanity bit-exact, `@cutx10`, `@cutm95@cutr20@cutx10`), using this fixed cut build only. No preflight loosening or bypass.

---

# READY decode3: cut2, fixed top-k expert routing sweep with teacher-forced quality gate and timing

## Exact command (coordinator only)
```
bash /srv/dev/projects/hy41-flash/decode3/work/cut-run.sh cut2
```
This runs `card.sh -m exact -c 0,1,2 -t 180 cut2` from `decode3/work` (so the log is `decode3/work/cards/cut2.log`, power log `decode3/work/cards/cut2-power.txt`) with engine `/srv/dev-bulk/builds/hy41/decode3/cut2/hy41_engine` (sha256 `797facdd672e74bc68d8a37b5aeb2ddfef1ce807206f8ad64c4de74cc42d66d8`), modules `/srv/dev-bulk/builds/hy41/decode3/cut2/mod` (SHA256SUMS checked), quality reference saved fresh in `/srv/dev-bulk/builds/hy41/decode3/cut2/qref-cut2/`.
Held-out gate command after a good exact reference: `bash /srv/dev/projects/hy41-flash/decode3/work/cut-w4-run.sh cut2-w4 [W4LIST]` (reads `qref-cut2`, no W4 kernel; default W4LIST=trunk).

## What changed after cut1 (INVALID)
- Root cause of cut1 garbage/5.57 ms: the 224-byte kernel argument was loaded by `last_args` with only 208 bytes, so the new cut fields (mass, rel, kmin, kmax) were uninitialized in every arm; exact also ran rebuilt cut kernels with the bad argument.
- Fix (commit 19c187ad): `SplitLastKA` is back to the exact release 208 bytes. Cut kernels have distinct names `vj_hy41_split_last_t_cut`, `vj_hy41_gu_s64_sl_*_cut`, `vj_hy41_down_sl_*_cut` with `CutSplitLastKA` 224 bytes (loaded with `s_load_dwordx4` at 0xd0); skip code is compiled only under `VJ_HY_CUT` / `VJ_GU_CUT` / `VJ_DOWN_CUT`.
- Exact arm A0 is the exact release plain arm from `draft2/work/en3-run.sh` / RAW-RACE 147.9: `ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64+downsl+engram3@card@lines@site2@ahead@two@ram@mix@query@last@trips@gate1@t2last@t2qk@in16@soon@t2out`, code list `nx-attn-en3.txt` (@site2), using the untouched release modules copied from `draft2/eng31/mod` (1e9e7784). `--exact` still disables cut.
- Cut arms have the same arm string with `@site3` and `nx-attn-en3-cut.txt` naming exactly the `*_cut` kernels.
- CPU proof (`decode3/work/cut2-exact-proof.log`): exact arm vs release 1e9e7784 replay on the same case/cards:
  - LAUNCH_LOG launch records identical byte-for-byte on all 3 cards: 16040 launches per card, `cmp` identical;
  - raw LAUNCH_DUMP launch-by-launch normalized: 5190 launches (2-step case, all cards), 0 differences; each side has 246 `split_last_t`, 246 `gu_s64_sl*`, 246 `down_sl*`: no expert launch skipped; raw argument words differ only in shared-host pointer addresses that normalize to the same buffer id+offset;
  - JUNK=1 address check PASS; cut choice simulator: cut kmax=0 and kmax=16 = 0 bytes different from release, kmax=10 renormalizes sum to 3.998.

## What the run decides
One load, 4 arms (first arm is exact reference):
1. exact arm A0 (release kernels, no `@cut`),
2. `@cutx16` (cut kernels, kmax=16, kmin=4, mass=rel=0: all 16 kept; sanity arm, must be bit-exact),
3. `@cutx10` (hard top-10, min 4),
4. `@cutm95@cutr20@cutx10` (keeps up to 10 while cumulative higher-rank mass < 0.95 and p >= 0.20*pmax, min 4).
- GEN cases en64/code64/de48/tool48/copyedit32 print continuation tokens and token-to-token timing per arm.
- KL cases klen/klcode/klde/kltool/klcopy: arm 1 greedy reference recorded; arms 2-4 teacher-forced on the same tokens; prints mean/median/p95/max KL(ref||cand), top-1 agreement, NLL of next token.
- Reserved `ffn_moe_weights_scaled` weights are available for later threshold selection; W4 fake-quant is not active in this run.

## Forecast (DERIVED/ESTIMATE, before the run)
- Exact: ~147.9 tok/s (~6760 us/step), unchanged from release; @cutx16: within noise / ~147-148 tok/s (cut split_last has 18 SGPR spills, watch this; bit-exactness is mandatory, timing sanity only).
- @cutx10: skips 6 of 16 experts -> about 500 us/step saved of the 1350 us expert gate/up+down -> ~159 tok/s (range 152-162; launch fixed cost and partial blocks not modelled).
- @cutm95@cutr20@cutx10: expected ~8.5 experts kept on confident tokens -> ~630 us/step saved -> ~162 tok/s (range 155-166).
- Quality: @cutx16 KL 0.000000, 0 logits differ; hard top-10 mean KL 0.002-0.02 and top-1 95-99%; gated should be lower KL 0.001-0.012 and top-1 >= 98%. (ESTIMATE.)

## Pass / fail rule (fixed before the run)
Verdict script: `python3 -I /srv/dev/projects/hy41-flash/decode3/work/cut2-verdict.py /srv/dev/projects/hy41-flash/decode3/work/cards/cut2.log` (tested on cut1.log: returns INVALID for the reused-prompt garbage).
- VALID / exact (mandatory, checked first): exact arm's prompt token counts AND first 48 generated tokens must equal `draft2/work/cards/climb91.log` for en, code, de and tool. Any difference -> whole run INVALID; do not interpret KL or timing.
- SANITY (mandatory): `@cutx16` vs exact must print `0 of N best logits differ` on every case, KL mean/max 0.000000 and top1 100% on every KL case, continuation tokens identical on all five GEN cases, BITS hashes equal on en/code/de/tool/copyedit, and timing within noise of exact. If not, FAIL: cut kernel is not bit-exact; promote nothing.
- QUALITY PASS for an arm: on all five KL cases mean KL <= 0.01 (hard ceiling 0.03 = owner's 1-3 % drift limit), top-1 agreement >= 98% overall and >= 95% on every text; continuation text on copyedit and tool identical to exact is required; en/code/de continuation differences are a warning unless KL/top1 pass. If a candidate fails, reject it.
- SPEED PASS: median NEW token-to-token time for an arm improves by >= 100 us/step against exact on the GEN cases (at least 3 of 5 cases and overall median >= 100 us/step); otherwise the arm stays off by default.
- Promotion only for an arm that passes SANITY + QUALITY + SPEED; else keep default off and use the KL/agreement numbers to choose the next gate (k=8, stronger mass/rel, W4).
- First run saves exact reference logits in `/srv/dev-bulk/builds/hy41/decode3/cut2/qref-cut2` for `cut-w4-run.sh cut2-w4` (W4 trunk fake-quant per tensor through the same gate before any W4 kernel).
