# Q3 audit: 24/16/24 + SKIP_IDX_SHORT + BAR0 fences + AQL chunking in batched verify (HEAD df41fc7, offline)

## 1. Does `VJ_DS41_SHARD_ATTN_24_16_24` reach verify? **Yes. No guard and no fallback.**
- The flag is read in one place only, `shard_attn_tp3::head_slice` (`core/ds41_shard_attn_tp3.hpp:39-48`). Every caller runs at load or lowering time (`vm_engine.cpp:2185,2346,4969,6809,7404,7564,7716,8004,8294`), so the per-rank program gets rows 12288/8192/12288 and groups 3/2/3.
- Verify builds its M-token kernels from those per-rank args and hard-codes no head count:
  - batch attn uses `kMlaHeadsMask` strip or `a.heads`, with `gx=heads*256` (`ds41_dispatch_hot.cpp:1171-1201`);
  - `fold_woa` / `fold_chain` read h0, nl, nr and `rows_a=512*rows` from the args (`ds41_verify_macro.hpp:41-63,91-100`);
  - woa_v3 sizes from rank-local `grid_y` groups (`ds41_dispatch_hot.cpp:1312-1340`);
  - the kernels read `csa_head0`/`csa_local_heads` (`verify_csa_v2.hip:209,248,423`; `verify_csa_attn_m.hiph:51,293`).
- Scratch is sized for the worst case: `partial_bytes` uses kMaxHeads (`verify_attn_abi.hpp:70`), and the woa v3 scratch is a max over the rank-local args (`vm_engine.cpp:10885-10898`).
- The only 360/384 admission limit is Raw-only (`RawSlice::fuse_dual_chain`, `vm_engine.cpp:14698-14705`, already widened in w69).
- With aligned groups, nl=nr=0, so the CSA "ultra" clearing condition is always met (`vm_ds41_dispatch.cpp:1812-1823`).
- Caveats:
  - No CPU test runs verify under 24/16/24. `test_ds41_verify_gu_woa_v3.cpp:222` uses the default env, i.e. 22/21/21.
  - No verify log uses the flag. The M=12 figure (203.74 tok/s) was measured before v67.

## 2. `VJ_DS41_SKIP_IDX_SHORT` in verify? **No effect. All indexer launches still run at every position.**
- The skip exists only in Raw replay:
  - the env is read at `vm_engine.cpp:16532-16540` (context bit 8);
  - `RawSlice::skip_short_idx()` (`:14772-14790`) is called only from `submit_raw_slice` (`:26108`).
- Verify lowering is non-scalar (`vm_lower_ds41.cpp:412`), so `raw_idx_fuse` is off (`:419`). Each of the 8 `index_source` layers (2, 8, 14, 20, 24, 28, 32, 36) emits:
  - iq `trunk_gemv_b` (4096x1280 W4) and iw (32x5120 Q8) (`:2211-2214`);
  - fp4 `iqf` (`:2302-2303`);
  - `idx_score` and `idx_select` (`:2118-2120`).
- `VJ_DS41_VERIFY_IDX_BATCH` only batches fp4/score/select over M (`ds41_dispatch_hot.cpp:1049-1107`, `vm_engine.cpp:20185,20218`). It has no position test.
- **Dead launches per step at pos0+M-1<512: 8 x 5 = 40.** Measured M=6 MRI (`wave44_xray/W44_XRAY_m6_gu_compact.log`):
  - select_m 8x27.2 us, score_m 8x15.4 us, fp4_m (iq share) 8x~10 us, about 0.42 ms;
  - iq and iw are inside the dense v4 w4a4 / q8 groups (88x35 us, 20x51 us), so about 0.2-0.3 ms more.
  - **Estimated saving: 0.5-0.75 ms/step at M=6 (about 2%), a little more at M=12.**
- **Porting trap:** every verify CSA kernel reads `sel` unconditionally:
  - `verify_csa_v2.hip:327-334`;
  - `verify_csa_attn_m.hiph:86-103`;
  - `verify_csa_mshared.hip:108-109`.
  
  Raw's `sol_csa` has an identity path `(cv <= n_sel) ? t-128 : sel[...]` (`vj_ds41_sol_csa.hip:52`). Verify needs that same identity path before the 40 launches can be dropped; otherwise it reads a stale `sel`. Keep the pool, ikey fp4 and cmp fp4 launches, which maintain the caches.

## 3. BAR0 collectives and fences in verify
- **Per-step collectives** (current defaults, AR_V5 + AR_POST_SPLIT + MACRO_FUSE + SHARD_ENGRAM_KV; W50A ledger `w70_opus_aql_launch_collapse/src/DIAGNOSIS_W50A.md`):
  - 40 attention AR/post (`ds41_dispatch_hot.cpp:358`);
  - 40 FFN AR/post (`vm_engine.cpp:20831`);
  - 2M Engram gathers, one BAR0 epoch per token (`ds41_dispatch_hot.cpp:604-610`);
  - 1 tropical head (`:1688-1692`).
  - **Totals: M=4: 89, M=6: 93, M=12: 105 per rank.**
- **`bar0_uc` is never set: confirmed.** The BatchDispatch to AqlPrebakedDispatch conversion copies only `barrier` and `system_collective` (`vm_engine.cpp:26337-26355`). Verify goes `submit_verify_prebaked` -> `submit_cached_prebaked(verify=true)` -> `strict_verify_fences=true, raw_fast_fences=false` (`kfd_runtime.cpp:3254`, `:~3290`) -> `assign_aql_verify_fences` (`kfd_aql.hpp:104-123`). That function always gives collectives SYSTEM/SYSTEM and has no agent_ok input.
- **Result: 178 / 186 / 210 SYSTEM fence operations per rank per step** (M=4/6/12).
- **Same UC mailbox: yes.**
  - `ds41_verify_boundary_rx` is the tail of `s.rx` from `peer_buffers` (`vm_engine.cpp:2766-2797`).
  - The engram rx is the tail of the same slice. The head flag is `s.flag+fl_b-256` (`:2808`).
  - The host side enforces `peer_rx[t]==ranks[t].rx` and `peer_flag==ranks[t].flag` before rebasing (`ds41_dispatch_hot.cpp:282-284,1450-1453,1670`).
  - The AR kernels (`verify_ar_post_v5.hip`/`.hpp`, `ar_post_m*`, `hc_boundary_m`, `engram.hip`, `head_batch.hip`) all use the same protocol from `vj_bar0_direct_push.hiph`: nontemporal glc|slc pushes, `publish_and_wait` = drain vmcnt, `__threadfence_system`, then flag (`:200-210`), wrap-safe poll, and wbinvl1_vol on acquire.
  
  So the reasoning behind the AGENT downgrade (`kfd_aql.hpp:126-137`) holds for verify as well.
- **What AGENT would need in verify:**
  - (a) Add `bar0_uc` to BatchDispatch and gate it on `s.rx_uc` like Raw (`vm_engine.cpp:9695`). The arena+`share()` fallback (`:2774-2781`) is not UC.
  - (b) Add an agent_ok parameter to `assign_aql_verify_fences`.
  - Host-visible writes (IoBlock `status`, `batch_toks`) are read only after the closing SYSTEM BARRIER_AND or a `kfd_memcpy` round trip, so they stay safe.
  - Nothing found in which a peer reads non-UC VRAM.
- **Estimate: -0.3 to -0.5 ms/step.** This scales W70's -0.25 to -0.35 ms for 83 Raw collectives; larger M means more dirty L2 at each release.

## 4. AQL chunks and host round trips
- The default path is the slice loop at `vm_engine.cpp:22414-22437` with `slice_cap=1983` (`:22172`).
  - Current `max_d` is about 652 at M=6 and 664/704 at M=12 short/long, so **1 chunk per rank, 1 submit, 1 wait, and no `wait_chunk_complete`** (`:26365` is not reached).
  - The prebaked path refuses more than one chunk (`kfd_runtime.cpp:2949`).
  - "1,602-pkt" and the old 1070-dispatch logs are pre-promotion counts. `chunks=2` appears only with MRI stamps (`tagged_cap=991`, `:22216`).
- The Engram 3-slice split (`:22342-22411`) needs `VJ_DS41_VERIFY_ENGRAM_ASYNC` or `ZERO_HOST`. **Neither is a promoted default.**
- **Round trips per step (default): 4, plus 1 if a draft is rejected:**
  1. `flush_uploads` -> `kfd_memcpy_u32` + `wait_idle` (`:19777`, `kfd_runtime.cpp:3594-3641`);
  2. the verify submit and wait (`:22420-22437`);
  3. `ds41_check_status` `download_many` (`:22469`, `:15530`);
  4. the preds download (`:22482`);
  5. undo-row copy + wait, only on partial accept (`:17173-17196`).
- **Estimate: about 0.06-0.15 ms/step. Not a major lever.**

**Bottom line:** both Raw promotions together are worth roughly 0.8-1.2 ms/step out of 29-52 ms. Real but small; the main verify cost is in the GPU kernels.
