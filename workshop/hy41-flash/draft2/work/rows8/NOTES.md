# rows8 lane log (draft2)

Branch base: 1e9e7784 (release build eng31). CPU only, no cards.
Goal: more than 4 rows in a verify pass; cheap form = two groups of <=4 rows
(k=4 lists of rows 0..3 and 4..7) interleaved layer by layer in ONE submit,
separate row buffers and a second inbox per card, no new kernels, causal KV
order (group A layer L writes cache rows of pos..pos+3 before group B layer L
reads them). Default off arm switch `@rows8` on top of @k4 + @spec + @copy.

## 22:45 audit: everything that stops at 4 (kernels, ABI, host, buffers)

### A. One-kernel / ABI limits (would need new kernel builds for a true 8-row launch)
1. core/hy41_ffn_abi.hpp:64 kSiteRowsMax=4:
   - vj_hy41_site4_rows / _rows64 / _rows64_duo / _rows64_relay (site4 rows form),
     engram3 rows (vj_hy41_rows_q8s8s_k2..4, vj_hy41_site_engram_rows_x):
     boxes are kRows=8 rows per tag half: cells in rows 0..3, lines in rows 4..7
     (kSiteRowsLineAt=4*kCells*16); kEn3SendGroups=2*kSiteRowsMax=8; site_row_args
     advances by r cells/sync; site_rows_plan M<=4; synth_guard M<=4.
   - True >4 needs kRows>=16 (or new box layout), site kernel templates/grids,
     site_row_args constants, split/engram3 records, new module builds + code lists.
2. core/hy41_split_rows_abi.hpp: kSplitRowsMax=4 (split_first2_rows, _walk4,
   split_pick2_rows, split_pick2_list): tag[4] arrays, rows<=4 in kernels, done
   counter kRowsRtDone=192 = 4*kDrStrips+64 in core/hy41_rows_step.hpp:329.
3. core/hy41_rm.hpp:12 kRmRows=4:
   - vj_hy41_rmc_sp_k2..4 / _win_k2..4, vj_hy41_rmq_k2..4,
     vj_hy41_rmi_in4_k2..4 / _val_k2..4, vj_hy41_rmk_core_k2..3;
     RmInKA/RmQkKA/RmCoreKA/RmValKA stride words + rm_row, LDS K templates,
     rows_share/rmc/rmq/rmi tables, rows_early_gate k<=4, rmc_groups(rows) heuristics.
4. ops/kernels/vj_hy41_down_rows_abi.hpp kDrMaxRows=4 (down_rows_* / _p, down_rt_*),
   ops/kernels/vj_hy41_gu_s64_rows_abi.hpp kGuS64RowsMaxK=4 (gu_s64_rows_* / _o),
   gu_rows_* and vj_hy41_rows_list rows<=4: down partials/out stride, 4-row expert
   classes n2/n3/n4 in the DownList byte, gu rows packing, once grid rows*16*48.
5. core/hy41_rows_step.hpp rows_dense / rows_attn / rows_rmi / rows_few / rows_rmq /
   rows_rmc / rows_experts: fixed kernel names *_k2..k4, arrays KA q[kSiteRowsMax];
   rows_merge rejects k>kSiteRowsMax. vj_hy41_rk_screen_k2..k4 + RkKA step arrays.
6. core/hy41_row_steps.hpp:16 kSpecRows=4: order_rows/list check only (tests);

### B. Buffers stopping at 4
- Row buffers RowAlloc K=kSiteRowsMax (tools/hy41_engine.cpp:243): every non-cache
  step buffer exists 4x: StepBuffers (cur, partial, qa, kv, gate, qr, q, qh, lat,
  o, ik, logits_r, ids, w, u, g, v, z, a, lp, rn, ekv, logits, best, iq, iw,
  score, sel), FusedBuffers (slots, lz, done, sync, attn tmp/sync/stmp/ssync/o/v[window],
  downsl scratch), beside tmp/done, lin qd/part, card inputs, per-row head thresholds,
  per-row StepInputs pinned, per-row engram3 sync.
- Inbox: kRowsInboxBytes = kSplitAt + 4*kSplitRowArea (4 split exchange row areas);
  site/exchange half boxes kRows=8: rows 0..3 cells + rows 4..7 site lines = full.
  No room for a second group of 4 in same inbox -> cheap form uses second inbox per card.
- Host arrays sized 4: row_age[4], lists_k[c][4][4], plans[c][4][5], early[5],
  Drafted d[4]/conf[4], copied[kSpecRows], result slots c*64+m*256 (collides with
  draft_out at +1024 for m>=4), raw[4*64*54], ram_row[4*16]; RowsExperts is per card
  (list/x/boost/part/done/part64/sync64 reused across layers; safe only when group
  A's whole layer ends before group B's layer starts -> layer-block interleave).
- kRows=8 in core/hy41_layout.hpp already holds 1 bonus + 7 drafts for exchange cells.

### C. Cheap form chosen (no new kernels, fits 23:45)
- New arm form `@rows8` (default off) on @k4 + @spec + @copy: only a copied round
  with 8 tokens fitting the cache region uses k=8; both groups are exactly 4 rows
  (rows 0..3, rows 4..7), so both merged lists have identical kernel sequence.
- Two row-buffer sets (row_sets=8), per-row inputs/thresholds 8, second inbox per
  card (same kRowsInboxBytes) with its own status word, peers2 for StepBuilder/
  fused/split patches, results rows 4..7 at pinned +2048+(c*4+m-4)*64, status2 copy.
- Merge lists layer block by layer: all launches of layer L of group A then all of
  layer L of group B (needed: expert list/done scratch is per card and reused);
  group A layer L writes cache rows pos..pos+3 before group B layer L reads them.
- Group B engram-rows markers do not wait again (host fills all 8 rows at group A
  marker); tagged grp=1 in RowLaunch.
- Launches per card: ~2x current k=4 list (~? measured below). The queue limit is
  1984 staged packets per un-flushed window (core/kfd_aql_ring_guard.h), not total
  per pass: rows pass rings doorbell every 24 launches, so 2x list is fine; also
  we log the exact per-pass launch count and check it against 1984 in replay.

### D. Forecast on edits (base12a/w4q1 edits.i32, exact final tokens, copy @cmin5)
- Exact replay of copy rounds from the logged 299 generated tokens:
  * k=4: 78 rounds (65 copy + 13 draft), 309 rows verified.
  * k=8 cheap: 48 rounds (35 copy + 13 draft), 329 rows verified (34 k=8,
    13 draft k<=4, 1 k=5 tail); draft steps same 13.
- Measured base12a/w4q1 edits: 299 tokens / 80 rounds = 278.9 tok/s (base12a),
  mean round 13.40 ms, k=4 verify pass median 13.20 ms (incl. ~1.0 ms Engram wait),
  draft step median 1.47 ms. Two k=4 lists in one submit cost ~2 x k=4 pass
  (no weight sharing, no L2 room: ~546 MiB weights/card/layer).
- DERIVED: cheap form saves one host round/draft handover per merged round
  (~30 fewer rounds) but verifies 20 extra rows on rounds where the copy match
  ended early; forecast edits = 280..292 tok/s (+0 to +4 %), i.e. near break-even,
  not the 25 % round drop suggests. A true 8-row kernel form (weight read once
  for 8 rows) would be much larger but needs items A1..A5 (new kernels + boxes).
- If cheap form measures slower than k=4 on the card, it stays off (arm switch).

## Implementation and CPU replay (eng34, branch hy41/draft2-rows8, commits 1091b76d, c5f577d0, 5f61a3d0)
- Files: core/hy41_draft_engine.hpp (hidden[8], draft row < 8), core/hy41_rows_step.hpp (RowLaunch.grp),
  core/hy41_uring.hpp (kDepth 512 for 8x64 Engram reads), tools/hy41_engine.cpp (@rows8 parse/validate,
  row_sets=8, inbox2 per card, peers2, result slots 4..7 at +2048, card input rows 4..7), tools/hy41_engine_rows.inc
  (build_now merges two 4-row groups and interleaves layer blocks, second status copy/check, copied[8], k=8 copy
  round only when 8 tokens fit room8, early/keep bypass for k>4, row_age[8], arrays 8).
- CPU replay with JUNK=1, SLIDE_K=66, edits.i32 300 tokens (rows8/replay-editsj2.log):
  rc=0, address check: 29871 launches PASS, CHECK JUNK downloads of junk 0 on all 3 cards,
  MEASURED ROWS8 first 8-row pass position 466: 1034 launches per card (< 1984 limit per un-flushed window,
  doorbells every 24 launches), SPEC8 rounds with 8 rows 36, all accepted 7/7 in stand-in.
  (Replay stand-in outside-address kinds are the existing card/tag word 0x21xx00000000 false positives, same 4
  kinds as replay33 base? diff: card/tag word; no real address outside.)
- @rows8 is default off; plain arm O8 in the same load uses row_sets8 but rows0..3 addresses/layout unchanged.
- Forecast edits: cheap form has 34 8-row copy rounds x 2 k=4 passes = same pass work as two rounds; it saves
  ~one host/draft handover per merged round (~30) but verifies 329 vs 309 rows. DERIVED 280..292 tok/s
  (+0..+4 %) vs 278.9; KEEP only if measured >= +1.0 %.
- Two-arm replay (plain O8 | O8@rows8 in ONE load, JUNK=1, edits 60 tokens): rows8/replay-two1.log rc=0,
  address check 50340 launches PASS, EXACT case edits 0 of 1557 best logits differ, 0 downloads of junk on 3 cards,
  ROWS8 1034 launches/card, 6 rounds with 8 rows.
- Plain-only replay (default off, row_sets=4, JUNK=1, edits 40 tokens): rows8/replay-base1.log rc=0,
  address check 20469 PASS, 0 downloads of junk.
- Verdict rows8-verdict.py tested on synthetic copies of real base12a lines: exact +7.6 % KEEP exit0,
  exact +0.39 % OUT exit4, malformed INVALID exit3.
