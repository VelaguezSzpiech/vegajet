# clctx: long context (64K / 256K / 1M). State file of the lane
Tools: `far.sh NAME BUILD "65536,262144,1048000"` = whole step and running decode at far positions (KV and index keys filled with repeated real rows, SPEED ONLY, never correctness).
`long.sh NAME BUILD TEXT WORDS` = real text with needles through the 64-row prompt path; the sequence is kept in /srv/dev-bulk/vj-ds41-swarm/clctx-state between runs of 300 s. Texts: work/long/n2k, n12k, n20k, n262k (.ids, .qa, .json; answers fixed 25 Dec 14:42 by mklong.py, each exactly once in its needle).

## What can wrap or be cut past 16,384 positions (read from the code, c91524bf + my commits; READ = no run)
| what | where | largest safe position |
|---|---|---|
| prompt tile: score rows and block mask | core/ds41_iq1m_tile.hpp:23 key_rows, :40 score=own*16384*4 bytes, :421 refuses pos+n > 16,384 | 16,384, refuses loudly |
| tile selector knows no candidate blocks: past 2,048 blocks layers 24-36 must see only the blocks chosen by layer 20 | tile.hpp:528-560 (keys/select with flags 0) | 16,384 (exact there: all blocks are chosen) |
| iq_tile_prefill input file | tools/iq_tile_prefill.cpp T1Input.open(f,65536), 49 KB of table rows per word | 65,536 |
| iq_prefill_decode real prompt | tools/iq_prefill_decode.cpp positions 8..2000, T1 input 4,096 | 2,000 (--long: 1,048,000) |
| draft loop prompt | tools/iq_spec_decode.hpp reads ids, reserves by position, no bound found | 1,048,576 |
| 64-row prompt path | core/ds41_iq1m_prefill_engine.hpp pos > 1048576-n refused | 1,048,576 |
| 64-row index: short/compact switch at 32,768 visible rows | core/ds41_iq1m_prefill_index.hpp group(), mask bank 64 x 32,768 = 4 MiB+ (static_asserts) | 1,048,576 |
| candidate blocks of layer 20 | core/ds41_iq1m_index.hpp:17-31 uint32 block ids, list 2,049 words, list_valid checks count, order and last block | 1,048,576 |
| packed keys for 24-36: 16,384 rows, row = 8*block+rest | index.hpp packed_rows / remap, checked by valid() | 1,048,576 |
| selection counts 16 bit + 16 bit in one word | ops/kernels/vj_ds41_iq1m_radix.hip count/emit, wave_score_m6.hip:1318,1402: stripe <= 4,096 rows | 1,048,576 (4,096 < 65,536) |
| union entry = 6 mask bits + 20 bits of row | vj_ds41_iq1m_csa_m6_abi.hpp:17, csa_m6_f32.hip:566-571 | row 1,048,575, exactly the end; no reserve above 1M |
| split of the scan over three cards | index.hpp cut(): only from 524,288 visible rows on, so only layer 20 (2/8/14 reach 524,288 only at the very end) | 1,048,576 |
| rotary angle float(pos)*freq | prefill_engine.hpp:408, csa_m6_f32.hip:1037,1406 (sinf/cosf with full reduction, not the hardware sine); position exact in 32-bit float up to 16,777,216, angle rounded to 0.03 rad near 1M like the usual float32 reference | 1,048,576 |
| KV offsets | one plane at most 302 MB, addresses 64 bit; 288ull/68ull everywhere in core/, kernels row*288 fits 32 bit | 1,048,576 |
| local window | 128 rows, pos % 128 | no limit |
| lent expert slots | ram_kv_tail.hpp safe_tokens = first row of the slot x ratio; ram_cache.hpp reserve_context revokes every slot with safe_tokens < end before the write | 1,048,576 |
| host copy of KV and keys | std::vector grows by doubling: a pause of one copy (up to 0.3 GB) at the moment of growth | speed only |
No silent wrap found by reading. The only hard stops are the tile (16,384) and the tools. Not yet proved by a run: everything past 2,000 real words.

## Prefix cache (read, 25 Dec)
- The server code has caches (core/prefix_cache.*, prefix_cache_12g.*, kv_ship.hpp, prefix_restore.hpp), but none is connected to this engine: Ds41Iq1mEngine::generate -> prefill -> reset_sequence() (core/ds41_iq1m_runtime.cpp:2338-2341, 2389). Every request reads its whole prompt again, on the old forward_batch path, not the tile.
- So a follow-up question on a 256K text costs the whole text again today. DERIVED: 262,144 / 488 words/s (tile speed at 1,200, which cannot run there) = 9 min, more with the 64-row path and heat rests.
- What it could cost: the state is 356 B per word-row (KV + keys), 0.23 GB at 256K, 0.93 GB at 1M, plus 2.7 MB windows; it lies in card memory anyway. KeptState (core/ds41_iq1m_speed_fill.hpp) takes and restores it; same session: only 2.7 MB of windows back, then the new words. Not built into the server.

## far1, MEASURED 25 Dec 14:53 (synthetic fill = speed only; one load; running decode WALK, 96 steps of one row, 16 steps of six)
| position | one row ms | six rows ms | index one / six | attention one / six | experts from RAM per step one / six |
|---|---|---|---|---|---|
| 1,200 | 11.88 | 31.6 | not split out here | 10.6 / 27.9 | 0.10 / 0.88 |
| 65,520 | 15.05 | 39.1 | 1.45 / 4.84 | 9.5 / 23.6 | 0.23 / 1.50 |
| 262,064 | 15.87 | 44.7 | 2.44 / 9.55 | 9.1 / 24.4 | 0.18 / 0.88 |
| 1,047,920 | FAILED | - | | | |
EXACT PASS (against single steps, both row counts) at 1,200 / 65,520 / 262,064.
Cause of the 1M failure (READ from the code): past 524,288 rows the scan is split; cards 1 and 2 put their scores at the start of Y, over the status words (float 5,120 of each row); the next layer merges them as an error. Fixed in IndexState::peer_score_first (build far2). Confirmation: run far2 (600,000 and 1,048,000).

## 25 Dec 15:0x, coordinator: one-pass index scan (switch idxbatch, bit 49, commit on iq1m/clctx, build far3)
- MEASURED in the trace far1.p262064: scan 7.67 ms for seven rows (one step of one row and one of six): 21 launches of 195.6 us (layers 2/8/14), 7 of 383 (layer 20), 28 of 31.3 (24-36, own keys per row).
- wave_score_mx4_m6 does six rows in one pass: old one-card test 738 us against 2,370 at 256K, bit-exact. The long path never used it.
- DERIVED at 256K: about 4 ms of 44.7 at six rows. CPU test tests/test_iq_index_batch.cpp: 1,056 cases PASS (idxbatch_cpu.log).
- Run far3 = fix of far1 and exactness of both arms at 262,144 / 600,000 / 1,048,000. The gate has no critical path beyond position 1,200: a speed proof needs one first.

## far3, MEASURED 25 Dec 15:10 (build far3, both arms alternating in one load, 10 pairs, synthetic fill)
- 262,128, six rows: 45.64 -> 41.62 ms with idxbatch (-4.02 ms, ranges do not overlap: 45.4-47.4 against 41.4-43.2). One row: 17.08 -> 16.36 ms, ranges overlap (15.9-19.0 and 15.4-18.5), not proven.
- EXACT PASS in both arms at 1,200 and 262,128, one and six rows. At 1,200 the switch does nothing (31.32 / 31.25).
- Ran into its 300 s before 600,000 was finished. 1M: run far4.

## far4, MEASURED 25 Dec 15:19 at 1,047,920 (build far3, synthetic fill, 3 pairs): the fix works, EXACT PASS both arms, one and six rows
one row 21.72 -> 20.45 ms, six rows 59.33 -> 50.13 with idxbatch; running decode (old scan) 18.41 and 59.6 ms; experts from RAM 0.28 per step (0.08 ms wait).

## 25 Dec 18:2x, points 1 and 4
- Why the far steps looked incomplete (READ + trace): chain_after_site and the push of the experts around the 8 index layers set no marks (32/32/24 instead of 40), and the prebuilt launches of attn_site carry no time signal (shown as BARRIER). Nothing is missing in the run itself.
- gate/: new step_crit_far.py (copy of clmri's vj_step_crit.py that adds these marks from the measured enqueue times, host_ready DERIVED, refuses any other pattern; untraced time has its own name), crit_refresh.py takes 262144 and 1048000, engine/critpath.py knows impact "position", 4 path files (arm 0, build b59a0032), 3 tests. Limits of other proofs unchanged: 1,687 proofs judged with old and new code, only idxbatch differs. Old versions: *.bak-far. audit.py still knows only 40-mark steps.
- idxbatch proof ab8fb343, written after far3/far4. Merge gate: b59a0032 PASS. ae76c09d, 109dc676, b0acaa37 have no "Proof:" line in the message: refused until the merge names a reason.
- Six rows not repeatable: csa_m6_union (six rows only) puts the picks into a hash table with atomicCAS; from 4,097 index rows on picks collide and the thread that comes first decides the order of the list, the attention sums in that order. CPU copy of the table (union_order.py/.log): 0 of 20 orders differ up to 4,096 rows, 20 of 20 above; entries and masks always the same. That this is the only cause is INFERENCE. Deciding test: repeats bit-equal at position 4,000, not at 16,000; or a sorted list.
- One row, 1M, arm 0 (COLD_REPLAY equal=0): that precheck step had 1 expert miss, later ones none; INFERENCE: expert order (VJ_IQ_EXPERT_ORDER is off in the sweep).

## 25 Dec, evening: points 1 to 3 of the next round
- Branch iq1m/clctx-staging = same files as iq1m/clctx, commit messages with "Proof:" lines (merge_gate.py takes a reason only from the message, not from proofs/COMMITS). Gate rc=0.
- long.sh NAME long2 n12k|n20k 0: real text, both arms, every needle with one row and with a six-row step (4 repeats, bit for bit). Checked on the CPU: texts, needles, arms, preflight. NOT run on the cards.
- idxbatch does nothing below 65,536 words (pack_min 32,768 index rows): at 12K and 20K both arms run the same launches. A real check of idxbatch needs n262k with 66,048 words or more (needles at 3,000 / 16,390 / 32,790 / 65,550).
- card_gate.py: kind "exact" does not list clctx, and "trace" would be the wrong name for this run. LANE=main ./long.sh ... for the coordinator, or add clctx.
- Time: 64-row path at most 14.6 ms per word (MEASURED at 129 words with checks, old run), rests at most 8 s per 448 words.

## 25 Dec 18:4x: --long repaired, switch unionorder
- long12a/b (main): heat guard, nothing kept. fc2e0c8d: rests end at 54/56 C, a step above 66/74 waits first, state every 1,024 words (synced, renamed, checksum), questions only if they fit. CPU: tests/test_iq_long_pace.cpp, long_pace_cpu.log. Build b/long3 (modules mod/u1). Card: `LANE=main ./long.sh NAME long3 n12k 0`, about 4 calls (model fitted by eye to the 5 s temperature history), same command with a new NAME.
- 7276d107: switch unionorder, bit 45, vj_ds41_iq1m_union_order.hip: order of first pick (row 0's picks in selection order, then the new ones of row 1, ...), NOT sorted by index row. CPU model 0 of 20 interleavings differ at all sizes (old: 20 of 20 from 6,000 rows on); real kernels in the simulator: same entries and masks, 16 cases (union_probe.log). Forecast mean of the cases 12.85 against 15.88 us per launch. Not run on a card. `./union.sh NAME long3`.
- Next: layer 20 at 1M (design, proof).

## 25 Dec 18:42, coordinator: 12K real text (long12c, d, e; build long3), MEASURED
- Rests hold: junction at most 82 in the questions, 77 to 79 while reading; 12,288 words in three runs, 375 s active + 155 s rests.
- By the key written before the run: one row 0 of 4, six rows 1 of 4, rc=1. READ afterwards: every code word is right in all 4 needles and both arms; only the last token differs, 339 (". + blank line") instead of 16 ("."). The hidden notes in the text end in the token 339 themselves: mklong.py encoded the answer without the blank line that follows it. So the key was wrong, not the model. Keys corrected from the .ids of the texts (all four texts), old ones in long/old-key. A formal PASS with the new key is still to come (20K).
- Six-row repeats: bit-equal 0 of 4 at every needle (relL2 1.5e-6 to 6.6e-3), index 6,144 rows, so above the 4,096 of the union theory. union1 tests it.

## 25 Dec 19:0x: layer 20 split (proof l20split), design
- Now, six rows at 1M (far4 arm 1): 6,547 us = scan 3,043, radix 1,887, score copies about 200 + waits about 70 per row. One row 1,108.
- New: q/w once to host, flag; each card mx4 over its cut for all rows (own 8.4 MB score buffer + 3.2 MB radix work, about 12 MB per card, 70 MB are free below the limit), radix_*_m6 locally (flags 5), cut_pack (ids + keys, 123 KB for six rows), push to card 0, cut_merge. Exact: cut_merge.py 77 cases, cut_probe.cpp with the real kernels in the simulator (cut_sim.log).
- Expected 1,534 us (scan 1,053 scaled from 395 at 131,072 keys; radix 367 scaled from 275 at 262,144; hand-over 114): 5.0 ms less. One row about 440: 0.67 ms less.
- Same path for layers 2, 8, 14 (peer keys exist for all four): six rows at 1M another 4.3 ms, one row 0.57 ms; at 256K six rows about 2.1 ms with layer 20, one row nothing.
- Mistake of mine: mklong.py made the answer key from the answer alone, last word "." (16); in the text the word is ".\n\n" (339). Old keys in long/old-key.
- `SIM_NOPAUSE=0` switches the pause OFF (any text does): never set it.

## 25 Dec 19:0x: index split built (4b00d6ca, build b/long4, modules mod/u3), NOT run on a card
- Switch bits 56 idxsplit20 (layer 20), 57 idxsplitlow (2, 8, 14). core/ds41_iq1m_index_split.hpp: cuts, buffer layout, launches. select_index: card 0 stages queries, pub, own third (doorbell early); cards 1, 2 wait, copy, own third, pack straight into card 0's score area, pub; card 0 waits, merges. One submit per card and layer.
- Threshold: rows x keys >= 393,216 and keys >= 98,304. So one row at 262,128 is unchanged in all four layers; six rows split everywhere there.
- The host never reads the abort word of the flag launches: a wait that gave up would have merged old data. cut_pack and cut_merge test the flag themselves and return ids 0xffffffff, which IndexState::valid refuses.
- Host staging at 577,536 to 738,304 shares memory with the staged windows (622,592 to 750,592). Harmless: the layer before a selection is not pipelined from 32,768 words on, its windows are recorded first.
- Keys on cards 1 and 2: already there and already written today (170 B per word and card). Nothing new.
- Card: `LANE=... ./split.sh NAME long4` = two loads (256k, 1m), three arms, all with idxbatch + unionorder. Tests: test_iq_prefill_flow_m6 (test_index_split), cut_sim.sh, idxsplit_cpu.log.

## 25 Dec: one row at 256K, where 2.3 to 2.4 ms over 16K come from (idle.py, traces union1, arm 0, median step)
- No card runs anything: 2,201 us at 262,064, 144 at 15,984, 117 at 1,200; 2,898 at 1M. Index kernels 1,681 us against 1,206 at 16K.
- Cause: from 32,768 index rows on the 8 index layers are not chained: the layer before is waited for, host starts the query part, waits, selects, waits, starts attention. prep and ffn are mostly moved time: attn falls by 2.7 ms.
- Idea (no proof yet): queue the long selection inside the chain as below 32,768. Needs the block list and the id remap of layers 24 to 36 on card 0, and the host check of the ids after the fact.
loop cycle 3: PROVE and CPU for l20split,idxsplit recorded, gate rc=0

## Long selection in the queue chain (proof `longchain`, not built)
- Idle time: `longchain_idle.log` (idle_layer.py, host_stall.py). Around the eight index layers, one row / six rows: 256K 1,873 / 3,021 us, 1M 1,791 / 2,687 (+303 inside layer 20 with six rows, belongs to idxsplit20), 16K (chained) 35 / 22.
- Goes: host waits for the end of the layer before, for query/new key, for the selection. Stays: host wait for the expert choice (router result), as in every chained layer; next layer is queued behind it.
- Precedent on cards: flow-chain-all40, all40_p16_ab2: 15.68 -> 14.88 ms with four source layers chained; 160 us per layer counted after taking off the other change. Gate credit 1,503.
- Design: queries for cards 1/2 to stage offset 909,312 (639,232 overlaps the staged windows once the layer before is still running); block lists of layer 20 stay on card 0 in an own buffer (ed_f32 and scores_ are used by the experts of the layer before: check in the launch dump); remap on card 0; launches excluded from the AQL cache at first or entered in its key; give-up = ids 0..511 + stop word, never 0xffffffff as an address.
- With idxsplit: cards 1/2 wait for card 0's query by flag, score, write packs, flag; card 0 merges. All queued, no host. Without it card 0 selects alone.
- Open: order_check needs the real launch list, so only after the build. Idle time elsewhere (343 / 1,202 at 256K) unexplained.

## Coordinator, 25 Dec (split2-256k, rc=0)
MEASURED at 262,128, six rows: off 41.32, idxsplit20 39.43, all four 37.87 ms = -3.46 ms against 2.1 DERIVED; one row unchanged. LEARN only after split2-1m,
both positions together, with the reason why 256K gains 1.4 ms more than derived (corrects the model for longchain too).
Runs over 180 s after the load: always VJ_BATCH=0 (COMMON.md).

## Longchain built (25 Dec, build b/long5, modules mod/u4, switch bit 58), not run on a card
- Correction: the MEASURE line of cycle 4 names split2-256k.p1200.tsv; the numbers come from longchain_idle.log (union1 traces at 262,064), the newest trace of that position is split2-256k.p262128.tsv.
- Card run: `./long5.sh NAME long5` (256K, one row, off/on). `both` adds six rows, `1m` the 1M position with idxsplit in both arms.
- Checks: order.sh, order_mut.py, bounds_all.sh (long5_bounds.log), long_sim.sh (long_tight.log, long_256k.log), `order MODDIR stop`; summary longchain_cpu.log.
- order_check.py cannot see an ordered overwrite of unread data (old query space): tests/lost_check.py does. tests/bounds_check.py needs DUMP.tsv.buf.
- Bugs found without a card: index kernels on cards 1/2 in the chain were looked up on card 0 only; after a stop the next step still queued the Engram work; the usual 10 s drain would have given the queues up before the cards' 20 s.
- Index kernels read nothing behind their inputs (simulator, exact buffers). Unmeasured kernels need 4,096 bytes behind their reads in the check.
- Tidy branch for staging: iq1m/clctx-tidy (c2bf2cd3).
- Slip: once stopped `du` by name (pkill) instead of by id; only own ids from now on.

## 25 Dec 20:45: longchain was not bit-equal (long5a-256k); cause and correction (d1df506d, build long6)
- MEASURED first differences arm 1 / arm 0: router weight layer 2 id 11 (last bit), window layer 4 (one code step), picks only from layer 20 on. Both arms repeat themselves: no race.
- READ + launch lists: the eight index layers took other kernels inside the chain (router bf16_row1_pub on card 1 for bf16_k4, post_y + hc_mix for post_hc, Engram of layer 14 dense_q5k_m6 for row1). Now they keep theirs;
  the faster set is switch longsum (bit 59). tests/same_math.py: 1 and 6 rows, 262,128 and 1,047,920, with and without idxsplit = same computing launches; longsum FAILS there.
- long5a measured the longsum variant (1.50 ms). The strict variant is not measured.
- Second cause, other effect: union1, far4 and split2-1m each have ONE odd one-row result, the first step after the fill, and exactly these had 1 expert in RAM. Without VJ_IQ_EXPERT_ORDER=1 the experts on the card are added first
  and the RAM expert last (test_iq_m6_step: 5 of 6 places change the order). long5.sh sets it for one-row runs. G2 at 1M: steps with a miss are not comparable bit by bit without it.
- NOT the cause of clrace3's two word series: those runs had ordered=1. Their RAM counts differ from step 30 on, the words from step 121.
- Hash of arm 0 at 262,128: the same in split2-256k and long5a (two loads, same switches). far3 has other switches and another reference (other fill), not comparable.
- Idle at 256K, one row, arm with longchain (longsum variant): 44 us per step, 2,049 before. No item of 0.5 ms left. Idle = no card works; a single waiting card is not counted.
- lost_check for the gate: gate_lost_check.txt.

## 25 Dec, late: longchain on the tidy branch, combined run prepared
- Tidy branch iq1m/clctx-tidy, HEAD ec6cc013 on top of c2bf2cd3: 91acb8fa longchain, 4166a2a4 longsum (other rounding), ec6cc013 verdicts, walk by arms, expert order test. merge_gate: PASS / none / skip. Worktree work/tidy, build b/comb1.
- longchain alone MEASURED (long6a-256k): 15.056 -> 13.543 ms, bit-equal 5/5. LEARN booked (1,680 forecast, 1,513 measured).
- combined.sh + combined_read.py (rules before the run) + combined_read_test.py. Kind "exact": not allowed for lane clctx, and -p is used up (two runs each). Whoever owns the combined run sets LANE.
- Six rows: "all off" is no bit reference (0/4 against itself without unionorder). Arm 0 has unionorder there.
- 256K against 1,200 words, one row: see LOOP MEASURE. Splitting scan and selection over three cards at one row: two thirds of 1,047 us less four hand-overs of 100 to 130 us = about 0.2 to 0.3 ms (DERIVED). Under 0.5 ms.
- G2 six rows at 1M: the steps had misses=0, so an expert in RAM is not the cause there. Open whether the fixed order (which also makes six rows and one row add in the same order) removes it; the combined run tells. Cost for six rows: not measured.

## 25 Dec, prompt tile past 16,384 words: map (read only, clprefill e7819ece), nothing built
- DERIVED scan cost: tile_keys 1.24 ns per row and key and card (tl15, joint23, 25 MHz clock). With the shortcut only layers 2, 8, 14 scan for every row: 1.3 s at 64K, 21 s at 256K in total. tile_select has no data above 1,200 keys.
- Tiles with more=true need no block lists: layers 20-39 do not run. Up to 32,768 words the 16,384 keys of the score buffer are enough. Above: scores in groups of rows.
- Last tile: layer 20 block lists and layers 24-36 below them. Without the mask that would be a SILENT error as soon as key_rows is raised.
- State after more=true has no windows for layers 20-39: KeptState does not know that, needs a mark and a refusal.
- n20k.state holds keys, KV, windows, NOT queries or picks.

## 25 Dec, evening: prompt tiles past 16,384 words, ready for the first card run
- Branch iq1m/clctx-tile aa4518ab (core unchanged since 9cf1be84, after that tests only), build b/long8, run script tile20.sh (reading rules in its header). n20k first, then 64K.
- Bounds test, far part: 14 injected errors, tile_mut.py. The first version MISSED "every group takes the query of group 0", and the shortened run missed "state mark forgotten" (it began in a marked state). Both tightened, both now fail as wanted.
- far_probe runs the real kernels in the simulator on real keys. It waits while cards measure (cards_busy in sim/card.py), so a timeout can hit without any result: a missing PASS line is no pass.
- Texts n64k, n256k with 8 needles: made with /srv/dev/opt/venvs/ds41-ref/bin/python3 long/mklong.py n64k n256k; keys end with the blank line (339) and are checked against the text.
- comb2, six rows at 1,047,920, step 2: ONE value (layer 17, position 1,047,921), the same in both arms and both passes. Scale bytes equal, so it is NOT a scale change. The log lacks the value. Two codes apart needs a difference above 1/512 unit = 4.4e-6 to 8.7e-6 of the block's largest value; near zero that is the smallest possible, elsewhere it is more. Open until a 1M run with tidy be001d32, which prints the value.
- comb1 died after the load (text too short): checked before the load and in --dry since tidy be001d32.
- comb2 figures are in LOOP.tsv as RESULT of cycle 5.

## 25 Dec, late: 64K prepared (all CPU)
- Logs of the final code: tile_mut.log (14 errors + control, aa4518ab), bounds_long8.log, bounds_tight_long8.log, lower_only_long10.log, far_sim64.log, far_sim_sel.log, engram_rows.log, bounds_own.log (merge 966f8739). First line = commit or source. A report quotes these files, nothing else.
- tile20a: tiles 1,448 to 1,463 ms, +0.32 ms per 1,000 words. 143 of 164 s were single Engram reads (8.0 ms per word). Since 95077093 96 words are under way: 0.85 to 0.89 ms per word, same bytes.
- tile64.sh NAME long10: float, 8 needles, fork (last 1,280 words from one whole state through a tile and through the 64-row path). Rules in its header. It starts only after n20k float has "4 4" in clctx-state/tile-long8-n20k.fa-0.done.
- Simulated: choosing 512 rows costs 2.6 times the scoring (tile_select 129 us, tile_keys 49 us per row at 16,384 keys). tile20a shows less than that. Watch at 256K.
- iq1m/clctx-tile-own 966f8739 = merge of b6200e6c, long tiles + 8000 refused in layout, open and step. Not used by the 64K run.
- Proof iq-tile-long: gate refuses only because catalogs/critpath has no 64-row prompt path. Not worked around.

## 25 Dec, 22:30: tile20b not passed (KV layer 14 0.1150, layer 20 0.1044, limit 0.10)
- CPU, state_pos.log: flat over the text from the first 1,024 words on, flat over the tile phase, nothing at card or 64-row borders. No border effect. Large single rows are mostly frequent words, spread over the text, hardly ever neighbours.
- Floor run ready: branch iq1m/clctx-floor a12f5d6c (worktree work/floor, objects objfl), build b/floor1, floor.sh NAME floor1. Rule in tools/iq_state_floor.hpp. Verdict logic tried on kept states: floor_judge.log.
- floor_limit.py / .log: sharpness of a limit relative to the floor. The median alone misses wrong rows below about 35 to 46 percent, the old limit too: a share of rows above 0.5 must stand beside it.
- iq_tile_state_cmp.hpp, tile20.sh and tile64.sh unchanged, lock stays.
- Serving map: interrupted, not delivered. Known: tiles give no taps of layers 37-39, so DSpark cannot be seeded after a tile prompt (seed_from_prompt wants the last 128 rows); draft 2.46 GB per card.

## 25 Dec, 23:00: serving map (reading and simulation only, nothing built)
- Pattern to copy: vegajet-public-release/tools/q4/vj_q4_serve.cpp (one thread owns the cards, core/server.hpp in front). ds41_chat.cpp gives the template. No Ds41Iq1m server exists.
- New words: six rows a step (feed in tools/iq_spec_decode.hpp) 32 to 40 ms = 5.3 to 6.7 ms per word, the 64-row path 23.6. Six rows are the better fallback.
- With thinking the template drops the old reasoning: every new message has to go back to a mark before the last <think>. KeptState::take(full=false) is that mark.
- Cache slots: 36 of its own, about 200 lent from unused KV, never given back after a long chat (high_water, core/offload/ram_cache.hpp:154). slots_a.py, slots_b.py + serving_slots.log: 36 slots cost 14 to 16 RAM experts per word in the mean of 43 texts, 136 slots 4.3 to 4.7, also when residents pay for them.
- Tile buffers at 1M: 617 MB private + 76 mailbox (float). Memory at 31.5 GiB: draft + tiles + split + 1M fit with the 12,615 experts of the draft file, 89 MB left.

## 25 Dec, late: server branch parked (order of the coordinator, WAVE1.md goes first)
Branch iq1m/clctx-serve, worktree work/serve, from ec239e3a. Committed: core/ds41_iq1m_chat_state.hpp (step 2 and the decode loop of step 4), tests/test_iq_chat_state.cpp, tests/test_iq_chat_state_mutations.py.
- Tests: 1,600 random chats of 14 messages against an oracle; each of 23 removed safeguards makes the test fail (serve_mutations.log). The six existing server test programs pass unchanged (build tree /srv/dev-bulk/vj-ds41-swarm/clctx-build/serve).
- Found: the model file says add_bos_token = false because its own template writes the begin word. A server that copies Qwen4's tokenizer lines would start every prompt without it. Set v.add_bos = true before tok.load. With it 8 of 8 dialogs are word for word the file's own template (serve_draft/dlg.cpp, ref.py).
- Tile and flow modules share no kernel name (305 kernels in mod/t1), so loading both replaces none.
MISSING: server program and its mock, tests over HTTP, the card wrapper (serve_draft/iq_serve_cards.hpp: a draft, NOT compiled; it needs a public half_read() in ds41_iq1m_runtime.hpp), a switch in Cache that withholds slots for 36 against 236 in one load, the card run of step 1 and its proof, registration of the two tests in CMake.
Decided: fixed slots (existing setting, 236) instead of returning lent ones.

## 25 Dec, 23:0x: permanent rule for the tile state, cause of csaquad, start of the attention core
- Tile branch iq1m/clctx-tile 977ed5d1: limits of WAVE1.md in tools/iq_tile_state_cmp.hpp (state and fork), test tests/test_iq_tile_state_cmp.cpp (54 cases). Kept n20k state: PASS, log state_rule.log. Build b/long11. judge20.sh NAME long11 (VJ_BATCH=0) writes the .done file of the lock, tile64.sh NAME long11 is next.
- For layer 14 KV and layer 20 the 99 percent limit is above 0.5, so the share rule (1.0 percent above 0.5) always speaks first there.
- early.log: 1.61 at 2,048 words is a low floor at the start, no border effect. Ratio by window of 1,024 words: 2.90 (0 to 1,024), 1.16 (1,024 to 2,048), 1.11 to 1.21 behind.
- csaquad: CAUSE FOUND. bank_mask bit i switches lanes 4i to 4i+3 of each row; kernel AND simulator (sim/card.py line 91, tests/test_values.py line 50) took lane mod 4. With the line corrected in a private copy the kernel fails there too (csa/bankmask.log). csasix has the same rowsum4.
- csa/forms.py NEW.s KNOWN.s...: instruction forms no card-proven kernel uses. For csaquad 8 of 155, bank_mask among them. csa/hazard.py: wait states (gfx906).

## 25 Dec, 23:4x: attention core for two to six rows (branch iq1m/clctx-csarows in work/tidy, switch csarows, bit 53, off by default)
- Kernel ops/kernels/vj_ds41_iq1m_csa_rows.hip, four variants: p2h5 (6 rows, 24 heads), p2h4 (4, 5 rows; 6 rows with 16 heads), p4h5 (3 rows, 24 heads), p4h4 (2 rows; 3 rows with 16 heads). P = parts of a group, as today's merge order asks: 2 for 4 to 6 rows, 4 for 2 and 3.
- One group = one token, one plane, 4 or 5 heads. A wave reads only the rows its token sees; scores of up to 62 rows first, then the values. Rows beyond 62 in one part: slow path, tested (SKEW=1), slower than today there; does not occur with 512 picks spread over the parts.
- Lane permutation swp (bits 0,1 with 2,3): the first two steps of the sum join banks of four lanes, so bank_mask can separate four sums.
- csa/: mk.sh (build), rows.cpp (probe; FORMS, REPS, SKEW, NOUNION, NANS, REALF, VISIBLE), suite.sh (34 cases), rows_cpu.log, real.log, sum_*.json, simc.sh. csarows_proof.py writes the proof, csarows_probe.sh NAME is the card command.
- The gate refuses until the shared simulator has the corrected bank_mask line and its version 09048da7610f stands in sim/VERSIONS (logs were made with exactly that line changed).
- NaN: a NaN code in a row poisons today also 24 values of a token that does not see the row; the new kernel does not. Only difference found.
- Build b/rows1 (mod/r1 = t1 + vj_ds41_iq1m_csa_rows.hsaco) by build_rows.sh (gates from grows/, objects objr/).

## 25 Dec, late: whole-model run of csarows prepared
- rowsmodel.sh (rules before the run: rowsmodel_read.py), build b/rows2 = tidy 3a327fd9, modules mod/r1. Off and on in turn, rows 1 to 6, 1,200 real words + far positions (repeated real rows). First load 1M, second 256K.
- New in iq_prefill_decode: VJ_IQ_SWEEP_SINGLE=0 (no single-step reference), VJ_IQ_PICKS=1 (union of the picks per selection, iq_pick_overlap.hpp), VJ_IQ_WALK=0. fit-code has 2,000 words, too few for a walk at two positions.
- The kernel file check refused csarows (file named after the start of its kernels): fixed in 3a327fd9. Build rows1 cannot run the switch in the whole model.
- rows1a: new kernel 17 to 21 % slower than simulated, old one right. Scalar loads ruled out by count. Instruction fetch suspected, not proven.

## csarows within 64 vector registers (26 Dec, commit 0e1cbfe1)
- rows3a was refused by the loader (80 registers, class limit 64). csa64/v.hip = the committed form: 63 (5 heads) and 55 (4 heads) registers, no spill, no private memory. Saved by: weights of a row in one register for all heads, row list in local memory, planes merged in two halves, one half of a row at a time and the weight sums parked in the path for more than 62 rows. suite.sh 34/34 bit-equal, real.sh = captured model data. live.py shows the registers in use per instruction, spill.sh where it spills.
- csarows never has more than 2 waves per SIMD (at most 240 groups x 2 waves or 120 x 4 with 5 heads), so 80 registers (3 waves) cost no time and are not the reason for the 17-21 % between simulator and card.
- Dry run now applies the loader's gate (core/ds41_iq1m_module_check.hpp) and rowsmodel.sh runs b/NAME/gate over every module: mod/r1 refused, mod/r3 passes. csa64/waiver.patch (80/80/80/75) is NOT applied.

## 26 Dec, 01:0x: csarows after rows3b, and the index at 1M (switch idxscan, bit 54; build idx2 still 63)
- Six rows use csarows only from 262,000 words (kCsaRowsSixFrom; rows3c 1.96 ms at 262,064, rows3b 1.60 at 1M, 0.10 to 0.17 at 1,200); the limit is part of the key of prebuilt launches. Between 1,200 and 262,000 nothing is measured.
- One row: "456>455" in the log means arm 0 (off) had one copy MORE. It is the first step after the fill (dmodel1, oneattn_ab16 show the same without csarows). lists.sh POS ROWS BIT compares launches, grids, addresses: same with csarows at 1,200, 262,128 and 1,047,856. ARM LAUNCHES counts two steps (warm pair).
- 16 selections at 1M: every second page is the same 512 picks for all rows, seen before each real selection. rowsmodel_read.py leaves those out: union at 1M 512/730/905/1095/1235/1328, forecast 1.64 / 3.08 / 1.57 against measured 2.00 / 3.61 / 1.60 for 3/5/6 rows.
- cff4ed90 idxscan: vj_ds41_iq1m_idx_scan.hip (idx_scan, idx_scan_list, idx_scan_pack, idx_select16k), core/ds41_iq1m_index_scan.hpp. Proof 556b3bbc. idx/suite.sh -> idx/cpu.log 35 of 35; idx/forecast.py = forecast; idxscan_probe.sh (one card), idxmodel.sh and idxmodel_read.py (whole model), build b/idx2, modules mod/r4.
- Late lists: the old kernel adds in another order; equal while the partial sums fit 24 bits (checked per head), else the kernel takes the old order and is slower (three rows 108 instead of 31 us simulated). How often real queries need it is unknown: the whole-model time shows it.
- Not done, one row at 1M: radix chain about 68 us per scan layer, cut_merge 23.5 us, q_prep.

## Memory fault idx1a (2026-12-26 01:25)
- Cause: idx_scan.hip built the query image address as `uint64(hi) << 32 | readfirstlane(lo)`; readfirstlane returns a signed int, so bit 31 of the low half filled the high half. Fixed in c551fa8c (uint32_t cast), header added in 0878a9df.
- Not seen before because simulator buffers start at 0x3000000000 and the probes stayed under 2 GB there; the launch check looks only at handed-over addresses.
- New checks: tidy/tests/address_halves_check.py (object code), idx/inflight.py (scalar loads under way), HIGH in idx/sim.sh and idx/cutsim.sh (buffers with bit 31 set, default on), idx/high.sh (also across a 4 GB border). An empty result counts as failure.
- b/idx2, b/idx3, mod/r4 hold the faulty kernel: never run them with idxscan (idxmodel.sh refuses). Use b/idx4 + mod/r5.
- SPREAD must be 3 or 9 (0 divides by zero); one row of 262,144 keys is not split.

## One-row step ranked again (26 Dec, comb2 arm 1, replay with true dependencies; m1/*.py, all numbers in m1/rank.log)
- No single structure is forecast at 1 ms at 1,200. Ceilings: both expert matrices at read floor 1.23, glue (copies, pushes, waits) at residual cost 1.03, dense at read floor 0.87, host round trip 0.08.
- Written and never measured on the cards: dnpub, waitcopy, listwait (clrace5 59239da2), obpub (onelayer 33e4ac63). In today's step 0.50 / 0.53 / 0.53 ms at 1,200 / 256K / 1M; with the p8 one-row matrices 0.84 / 0.88 / 0.89.
- Folding a wait into a matrix kernel is refuted (oneattn, +181 us, LEARNED.tsv).

## Draft passes ranked (26 Dec; m1/draft_*.log, m1/one_*.log, m1/prose.log, m1/ram.log)
- 'next' = targetrows2/comb2 with p8, gu_deal, down_toks (+ gap), idxscan taken off: mix 21.4 ms at 1,200, 23.7 at 1M. No kernel structure left with evidence for 1 ms over the mix; routed experts are the only block large enough (3.76 ms to the read/multiply limit).
- IQ1_S: 1 ms needs 43 % of the gap of gate/up AND Down closed. Simulated rates: gu_deal 1.47 T, down_toks 1.66 T row-weights/s; one table read instead of three (the down_toks form) is worth only 0.11 to 0.17 ms over the mix for gate/up (DERIVED: gu_deal launches at the simulated down_toks rate 1.58 to 1.66 T/s, 13 layers).
- Real prose (prose_p12k) waits 2.6 ms per draft pass for experts from main memory; man pages 0.4 ms.
- Prose limit with the present draft model (DERIVED from prose_p12k, m1/prose.log): today 87.8, next 96, all matrices at the limit 120 tok/s with the recorded RAM waits (134 without).
- Early fetch (arm 44 against 41) was never timed on p12k: 0.27 ms per draft pass at the saving measured on man pages, 1.18 ms at the simulated one. Needs a card run, no build.

## RAM waits and the draft in prose (26 Dec; m2/*.py, *.log). Nothing built, nothing submitted
- Units: 2.6 ms RAM wait is per pass of 2 to 6 rows (48 of 92 steps); per step it is 1.73 ms (MEASURED). With the 2.74 ms outside the pass 4.47 ms per step, not 5.3.
- Early fetch on the recorded p12k routes, real step sequence (ramsim.log, SIMULATED, guesses drawn from the hit rate of 12 texts): wait 1,507 -> 831 us per step; less 270 us work 406, about 340 after the drawing error at two rows, 62 at the 45 us per expert of the man pages.
  Bundle with word choice 543: 605 to 949 us per step = under 1,000. The gate's calculation leaves 637 to 818 (credit.log). Per pass of 2 to 6 rows it prints 1,001, only because it lifts the measured 543 to 637: 907 without, NOT a pass. On p12k itself the word choice gave 332 us per draft, not 543.
- Outside the pass, per step: Engram 0.26, draft 2.16 (cards about 1.88: body 1.31, head 0.57), commit 0.20, rest about 0.12.
- Starting the next draft early: needs the state entering layer 39 and the next word. After layer 38 every card is idle only 0.06 to 0.24 ms (tail.log); next draft word right in 22 of 76 fully kept steps (guess.log). Refuted as a gain of 1 ms.
- Placement: chosen from other texts it is worse (clrace3 place_p12k). 300 swaps that follow the text: p12k 3.35 -> 1.62 RAM experts per word, four other long texts 0.89/0.74/1.08/1.27 -> 0.75/0.77/0.88/0.99 (follow.log, SIMULATED).

## 26 Dec: one merged version, iq1m/clctx-all 860a3668 (worktree /srv/dev-bulk/builds/ds41-iq1m-clctx/all, build all2 from 98a2c37b; 860a3668 changes only a test)
- 288ca59e + idxscan/idxcut (2b684043) + c53db64a (gudeal bit 62, downtoks bit 36, both off). 48 switch bits, flag slots 0 to 12 (7 free) with one user each. Conflicts only in lists of names and kernels.
- CPU: work/all/cpu.log. With all new switches off the launches are those of 288ca59e. With every switch on, gudeal and downtoks too, order, lost data and bounds pass at 2 to 6 rows.
- At 262,064 two and three rows split only layer 20; four to six rows also layers 2, 8, 14; one row only the late lists. So idxscan gives less there: DERIVED 0.42 / 0.74 / 1.47 ms at 1 / 3 / 6 rows.
- Run prepared: work/all/allmodel.sh NAME, proof long-all, rules work/all/read.py (fixed before the run), forecast work/all/forecast.py. DERIVED draft mix 29.4 to 25.7 ms at 262,064 (low 3.20 saved), 30.3 to 25.2 at 1,047,856 (low 4.03 saved).
- idx1e ended with rc=75 (junction 82 C at its end, all values and bits printed): the gate does not take it as a probe, the proof uses the simulated kernels for the scan.
- The final verdict of card_gate.py for long-all is not known: loop steps PROVE and CPU accepted it, the gate itself judges when the run is submitted.

## 26 Dec: ship branch iq1m/clctx-ship d9ee26a2 (worktree /srv/dev-bulk/builds/ds41-iq1m-clctx/ship, build ship1 from 9d4a084d; d9ee26a2 changes only a test)
- clctx-all 860a3668 + staging aefa3c7f. All decode switches off by default; the prompt default is staging's. Named sets: VJ_SPEC_OPT_M1=ship-row1, VJ_SPEC_OPT_M6=ship-rows (2 to 6 rows, with the expert switches 0x4000081200000000).
- CPU: ship/cpu.log. Prompt launches equal to staging in 15 dumps. 144 decode lists equal to clctx-all, order, lost, bounds pass. 72 lists have the kernels and sizes of staging; the one FAIL (1M, one row, long) is the recorder's note of what cut_merge reads, equal with the same note on both sides.
- test_iq_prefill_rollback did not compile since the p8 merge (also in clctx-all); mock fixed.
- p8 and the 8-bit prompt: refused before the first launch (TileStep::read). The six tile_q5k_*_p8 modules were missing in all2; they are in ship1 and in tile_modules_ok when VJ_IQ_DENSE_P8=1 or 3.
- Rewriting p8 costs 1.82 to 1.90 s there, 0.30 to 0.36 s back (prose1): pays only from 7,400 to 10,200 written words. Two copies cost 0.65 to 0.98 ms per word, more than p8 saves. ship/pays.log, ship/twocopies.log.
- NOT there: a program that reads the prompt with tiles and then writes with drafts. iq_tile_prefill has the tiles, iq has the drafts.
- Rejected rows (ship/left.py, left.log): of K/V and index a step reads only slots of kept places. Work-buffer counters are written only by kernels that set them back to 0. The recorder notes 4 bytes for the csarows counters, the kernel can use more; nobody else writes there.
- all1b: all rules hold, mix 29.01 to 24.90 ms at 262,064 and 30.37 to 25.17 at 1,047,856. IDXSCAN prints one line per number of rows from 9d4a084d's parent on; all2 still prints one.

## 26 Dec: one program for prompt and draft loop, `iq --chat` (branch iq1m/clctx-chat, worktree /srv/dev-bulk/builds/ds41-iq1m-clctx/ship, build chat1)
- tools/iq_chat_run.hpp: messages through TileStep::read (default of the engine), answers through arm 41, state goes on. VJ_CHAT="a1,a2;b1", VJ_CHAT_READ=tile|six, VJ_CHAT_CHECK=1, VJ_SPEC_LONG_END.
- Draft model: TileStep::taps (clprefill 7b490284) + extend_from_tail. A later message asks the tiles only for its own last min(new, 128) rows; rows held back by the lazy commit go first.
- The word written last is not in the context: it opens the next message. An answer that was cut off gets its end word (1) there.
- Past 16,384 words of context the tiles refuse (block mask of layer 20): six words a step. p8 matrices: messages with normal math, no 8-bit room, no Engram copies.
- Engram rows of a message come from the disk: 0.72 to 0.80 ms per word without cards (chat/rowsread.cpp, MEASURED). Every prompt speed so far had them ready in memory (iq_tile_prefill reads them from its .in file).
- Compute queues start after the tile buffers are mapped, as in the tile tool; the draft model is loaded after that, as in --spec.
- chat/: mkchat.py (Python of /srv/dev/opt/venvs/ds41-ref), messages.txt, chat.sh (--cpu | NAME KIND), read_chat.py (rules before the run), cpu.log.

### Memory of the tiles as expert slots (planned, NOT built)
- Joined program, per card: 466.4 MB private + 75.6 mailbox + 144.2 Engram copies, 92.4 MB free under 31.5 GiB (DERIVED). clrace3's 64 slots need 127.3 MB more than 36: they do not fit beside it. 56 do.
- No back and forth is needed. Up to 16,384 words the K/V area planned for 1M is almost empty and already lent as about 197 slots; more slots bring next to nothing there. Past 16,384 words the tiles
  cannot read any more (they refuse), so their memory is free for the rest of the chat. Give it away ONCE when a chat passes 16,384 words, take it back when a new chat starts.
- Gain at 1M, clrace3's SIMULATED table slots1m_steps.log, text p12k, full-size slots: +133 MB (65 slots) 1.87 to 2.55 ms per step, +675 MB (184 slots) 3.68 to 5.06 ms. Private + copies + free = 703 MB. The mailbox stays (shared memory of another kind).
- Give: wait for the cards, release nothing, only add the addresses. The Cache takes any address, but its list is fixed when it is built: enter the slots at the start as "closed" and open them
  (clrace3's Cache::restart(n) is nearly that; it must be able to open a second group and keep the contents of the first). Two regions, 102 + 28 slots of 4.55 MB.
- Take back: no open lease, copies under way finished, entries closed. Nothing is copied back: the experts are in RAM, the tile memory holds no state between prompts; only the Engram copies are made again
  (4 x 36 MB per card from card to card: shards[] must be marked empty, copy_shards then runs with the next prompt).
- Must be checked if built: known address ranges of the address check, the prebuilt launch arguments of the flow (an expert address may now lie outside the slab), the order "take back, then TileStep::read".
- Own buffers of the decode path, summed on the mock device (DERIVED, 26 Dec): 204.8 MB on cards 1 and 2, 220.2 on card 0, of which 178.3 MB are index planes of the K/V area (counted there already): 26.5 and 42 MB,
  code 2.9 MB if it lies in card memory. Tiles 686.2 + 42 + 2.9 = 731 of the 938 MB reserve. The mock knows no queues, rings or page tables, so the true rest shows only on the cards; nothing was lowered.
- Slots with the joined program (dry run): VJ_IQ_CACHE_SLOTS=56 leaves 2.2 MB, 57 is refused.
- read_chat.py checked with test_read.py (good log accepted, 6 of 6 bad ones refused); answers.py shows the answers as text. rowsread.log: 0.74 to 0.80 ms per word, all compared rows equal.

### After the audit of the ship branch (clrace3/work/AUDIT.md), 26 Dec
- FOR THE USER: "[quote removed]" does not cover the draft model. Unlike staging it has on by default: split attention, joined launches, U4 products, late commit
  (off with VJ_DSPARK_{ATTN,LAUNCH,U4,COMMIT}_OLD). Coordinator: stays on. It concerns only what the draft model proposes and when, not which word is accepted.
- Kernel source: rebuilt, all 232 registered modules in use are byte-equal (chat1/km.py, km.log), the four BF16 prompt modules too. Three files have no entry of their name
  in the manifest: csa_m6_f32.v0, post_y_pf, prepare_pf (the last two only for switch flagpeer, which is in no set).
- Without switches a step had 4 blocking uploads of 64 bytes more than staging: gone. The recorder test "peerflags" checks that a late switch-on still clears first.
- VJ_IQ_DENSE_P8 other than empty, 0, 1, 2, 3 and swapped ship-row1 / ship-rows are refused.
- all1b ended with rc=90 (one expected text was missing; the print was repaired later), ran without the four expert switches and with p8 as a second copy. The full set ship-rows has NO card run yet.
- First check of f2bafbdd: 2 of 15 prompt dumps other than staging (hand, cedhand). Cause: the merged test had the values for the draft model on in these two. Now only with VJ_DUMP_TAPS=1.
- The settled FAIL line (1047920, one row, long) is gone when both sides use one recorder: PASS, 1309 launches, copies equal too.
- FOUND 26 Dec: a pass of the draft loop did not read VJ_SPEC_OPT_M6 when VJ_SPEC_OPT_M1 was valid ("||" in iq_spec_decode.hpp, since ab95478b); 2 to 6 rows ran with VJ_FLOW_OPT.
  slots1m was hit; prose and prose2 not (M6 was the same value as VJ_FLOW_OPT). clrace3 repairs it. No other setting in this tree has the pattern.
- Repair 774ffb4f is in iq1m/clctx-chat (c43ceefb) and iq1m/clctx-ship (7ed926e9). The three audit repairs (b3e9be29) are on clctx-chat only, which contains all of clctx-ship.
- tests/test_chat_masks.cpp (65b30c86), log chat/masks.log: kernels of an answer at 1 to 6 rows with the settings of iq --chat. downtyped only gets shapes that downtoks leaves over;
  in the mock none are left, so it is shown with downtoks taken out. The experts of the mock are made up: the numbers of launches say nothing about real text.
- chat run: bash chat/chat.sh NAME "trace: ..." ; no proof name, because there is no speed claim (Proof: none).
- Final CPU state (chat/cpu.log): build c43ceefb, later commits tests only. 15 of 15 prompt dumps as staging; 120 decode lists with switches as clctx-all; 24 without switches as staging
  (two more flag fields in main memory are cleared by the processor, no launch); 72 same_math including copies; 17 engine tests, 235 modules.

### chat1 (26 Dec 05:40) stopped at the start, cause found on the CPU
- Weights were loaded (72.8 s), then "enable_flow_m6: failed to zero rank workspace counters" after 1.6 s of kernels. No prompt was read, nothing measured.
- Cause: --chat started the compute queues only behind the tile buffers (as the tile tool), --spec starts them right after the weights. enable_flow_m6 uploads, an upload is a launch,
  and enqueue_kernel refuses silently without active queues. First upload: csa_counters, card 0, 96 bytes. In the log: line "queue flush: 3 cards" is missing; the copy queues of all three cards are there.
- The tile tool may start its queues last because it never enables the flow path. My dry run ends before the cards and no test ran the start of --chat: that was the gap.
- Repair 3c51e9c6: --chat starts the queues where --spec does; the tiles are mapped behind them, as the draft model's 2.4 GB always are.
- upload_to_vram prints and keeps card, address, size and reason (Device::upload_error); enable_flow_m6 passes it on.
- Checks: tests/test_chat_start.cpp + chat_start_cut.sh (start cut out of the tool; FAIL with chat1, PASS with chat2), tests/test_upload_refusal.cpp (real runtime). start_chat.sh runs both, chat.sh refuses without them.
- Not covered on the CPU: whether the driver maps the tile buffers with running queues (the same kinds of calls run there in every --spec), page faults, the draft model's files.
- Next submission: chat2, build chat2/. LANE=main bash chat/chat.sh chat2 "KIND: reason" when the coordinator submits. chat_main.sh still names chat1/ and refuses by itself.
- chat2/ checked (chat/cpu_chat2.log, start.log, chat2_cpu.log): 15 of 15 prompt dumps, 120 decode lists with switches, 72 same_math, 17 engine tests, 235 modules; the 24 lists without switches differ from clctx-all as before (4 flag uploads less).
- check_chat.sh now ends with clear_lists.sh (chat2 only, fixed paths): checksums to chat2/lists.sha256, then p, l, s are deleted. The lists of the first chat2 check were deleted by hand before that, without checksums; result in chat/cpu_chat2.log. Waiting for the chat2 run.

### chat2 (26 Dec 06:25): rule 2 failed, limit 5e-2 not measured
- Cause of the limit: my guess, taken over from kMaxRel of the step comparison (one step of six rows against single steps from the SAME state, logits). chat2 compared 1,200 words read in two ways, states drifting apart, and streams before layers 37 to 39.
- why2 (MEASURED, 60 words, logits, same kernels): fixed widths 2 to 6 against one word a step: median 0.015, but 3 to 6 of 60 rows over 0.05, largest 0.18 to 0.25. One flipped bit: up to 0.21.
- Bound from the log (DERIVED, rows of equal length): 0.181 pooled with a worst row of 0.822 = at most about 6 rows of 128 as bad as the worst. The log has no row numbers.
- Control: tools/iq_chat_layout.hpp (rule), VJ_CHAT_LAYOUT, tests/test_chat_layout.cpp, chat/layout.sh, chat/read_layout.py; build chat3/ = a2510708. CPU: chat/chat3_cpu.log.

### chat4 (26 Dec): chat() itself on the CPU, time inside a message, refusals, windows of later messages
- Branch iq1m/clctx-chat4, commit 279db52d (on a2510708), worktree ship4, build chat4/. core/ unchanged: engine objects and modules are copies of chat3's. NO card run.
- tests/test_chat_run.cpp + chat_stand.hpp: real chat(), read_tiles, read_six, write_on, target, drafter, loop, DiskRows; stand-ins for cards, main model, draft model, disk reader. Not covered: anything the cards compute, the real TileStep.
- A last step takes drafts back only when the end-of-answer word lies in the middle of the drafts; an answer that is full ends with a step that kept everything.
- Time: tiles need 1 s + words/250, six a step 0.5 s + 10.2 ms per word (careful side of chat2); the clock is asked at layer 1 of every tile, before every six-word step, answer step and inside pauses. Limit VJ_SPEC_LONG_END minus 3 s for reading.
  A pause for the heat could last 4 x 20 s without the clock. After a reading that was broken off the context is not used again; the program ends without PASS.
- VJ_CHAT_WINDOWS=1: chat/windows.sh, reader read_windows.py, rules fixed there. The first form of the place rule (sum over all rows) missed a shift of 62 of 128 rows; now blocks of eight. On real rows the block rule was never measured: false alarms are possible, look at chat3 first.
- Logs: chat/chat4_cpu.log, chat/chat4_refusals.log. Scripts: build_chat4.sh, check_chat4.sh, refuse_chat4.sh in the build folder.

### chat5 (26 Dec): audit points of 279db52d, a long chat, bundle against normal math. NO card run, nothing submitted
- Branch iq1m/clctx-chat4, commit 5cf92e30, build chat5/ (engine objects and modules copied from chat3). Scripts in the build folder: build_chat5.sh, check_chat5.sh, refuse_chat5.sh. Logs: chat/chat5_cpu.log, chat/chat5_refusals.log.
- Start check: rule 2 is the first word only; the distance is printed and not judged (5 % was my guess, refuted by chat3). VJ_CHAT_LAYOUT keeps chat3's rule.
- Normal math in a chat is read tile by tile with pauses (same tiles as one call: without replay the split is min(cap, rest)). Math is chosen for the whole message, not per piece; the test found that mistake.
- A: chat/long.sh, texts long.txt, reader read_long.py. Starts at 12,288 kept words (/srv/dev-bulk/datasets/ds41-iq1m-clctx/p12k.state/.ids, copy of clrace3's p12k), so the state check covers 12,288 to the end, not the words before.
- B: chat/quality.sh, 16 texts quality.txt (mkquality.py), positions quality.tsv, reader read_quality.py. Rule = unchanged copy of clprefill's verdict.py (bundle_rule.py), approved by the user on 25 Dec for qual5.
  The rule fails harmless material in about 12 % and leaves 23 % undecided (its own simulation, verdict.py rates). Not changed. Draft words per step and equal first words have no accepted limit: reported only.
- test_read5.py checks both readers on made-up logs, 60 seeds per case.

### merge-dec1 (26 Dec): candidate on staging aefa3c7f, HEAD 231dd77c, build dec1b/. Not merged anywhere, no card run
- Contents: 5cf92e30 + b8c8b690 (the latter holds 19f52766 and 774ffb4f). Worktree dec1/. Scripts and logs: work/dec1/ (build, lists, rest, check).
- Conflicts: tools/iq_spec_decode.hpp (5 places, both sides), two tests; tools/iq_prefill_decode.cpp merged silently wrong (memory beside the experts defined twice: chat 938 MB, auto slots 200 MiB, else 900 MB). index_split.hpp: no conflict.
- Lists: staging = same launches, copies, order in 72 of 72; at one row with live switches one 64-byte status word lies elsewhere. The host clears 192 bytes more of its own stage at the start of an epoch (clear_stage_flags).
  chat4 byte-identical 48 of 48. draft8 equal 24 of 24 after its four flag uploads before the step (flagpeer is off) are counted out; compare with -O3 objects, the recorder sees instruction widths.
- test_spec_start had "active = true" fixed and would not have seen chat1's mistake; the queue start is now cut out of the tool.
- An "echo $(basename ..) rc=$?" prints the rc of basename.

### Prompt math of a chat on main or a server: VJ_IQ_PROMPT8=0 (26 Dec, after bundleq1 to 3)
- Bundle check NOT DECIDED = no pass (11 of 16 texts whole; loss +0.0110, upper bound +0.0250; KL x2.57, upper bound x3.70). All approved runs are used. So main and a chat server must read with normal math and without the shortcut.
- The ONE setting: VJ_IQ_PROMPT8=0 in the environment of iq --chat. The test version's own default (bundle up to 4,096 words) is unchanged.
- READ: prompt_math::plan() then returns no 8-bit product, no shortcut (replay 0) and none of the exact extras (set 0). read_tiles() takes the same function: r.fast is false, TileStep::math becomes plain for every tile
  of the message, and a reading that launched any 8-bit product ends with an error. Longer contexts than 4,096 words are read this way already; past 16,384 words six a step through the decode path, no 8-bit math either.
- CPU, launch by launch (test_iq_tile_bounds, "PASS default of the prompt": 11 prompts and turns with normal math, one of them 0 to 1,200 with VJ_IQ_PROMPT8=0): dot8 = dot16 = 0, shortcut 0, all 40 layers on three cards with q5k products only, any 8-bit kernel fails the test.
- Cards, the same branch: bundleq1 to 3 read every text with normal math (1,200 words in 3.7 to 3.8 s against 2.1 s with the bundle); chatlong read 3,700 words behind 12,288 ("normal math, 3 tiles"). The variable itself has not run on cards, only the two other ways into the branch.
- Cost: 1,200 words 3.75 s instead of 2.1 s (MEASURED, with disk). A wrong value (9) is refused at the start.

### merge-dec2 (26 Dec): decode kernels on by default, and the audit of merge-dec1. Build dec2b/ from ed3ee580, no card run
- Commits on 231dd77c: 836bc914 (default), ed3ee580 (audit). Worktree dec2/. Scripts: dec2/ here and *_dec2.* in the build folder.
- Unset VJ_SPEC_OPT_M1 / _M6 = ship-row1 / ship-rows; "staging" = the sets of before; any other value wins. decode_masks() is the only place. Other modes of the program follow VJ_FLOW_OPT. An explicit VJ_FLOW_OPT does NOT hold the default back in --spec / --chat.
- Without VJ_IQ_VERIFY_FLOW=1 none of these kernels exists: the start line says NOT IN USE. With it, VJ_FLOW_KA_VRAM=pool is needed, else refused before the cards.
- P1: is_spec is true for --chat too. Same trap found with VJ_SPEC_SAMETEXT (would have stopped after loading), VJ_SPEC_SLOTS, _HUNT, _CONTROL: refused for the chat.
- plant_dec2.py plants the audit's missed faults: 11 of 11 caught. book_dec2.sh = dry runs of main() for memory and refusals.
- Hand-overs with flag and data in different memories (path_dec2.sh, path_rules.py: long-chain recorder plus clrace3's rules for the two flag switches). At 1,200 the ship sets add none. At 1,047,744 the long chain adds 104 (one row) and 190 (six rows)
  and takes 42 and 252 away. Open -> with flagpeer / flagbeside / both: 1,200 one row 358 -> 118 / 280 / 40, six rows 992 -> 352 / 680 / 40; 1M one row 406 -> 166 / 308 / 68, six rows 912 -> 272 / 700 / 60. Of the NEW ones both close 68 of 104 and 162 of 190, all by flagbeside.
  Left with both: 40 post_y status words read by the host, 16 copies of card 0 read by cards 1 and 2 at 1M, 12 or 4 marks of card 2 read by the host. No wrong value is known from any of them.
- Card run of the kernels alone: dec2/kernels.sh 12k | 1m | 1m2, rules in kernels_read.py, fixed before any run. Arms: no flagpeer / flagbeside, no p8, 36 slots.

### 26 Dec: proof kernels-1m, disk, tile memory as slots
- Kernel run: only 1M, card.sh -p kernels-1m (commit fc2a4733 on iq1m/clctx, loop cycle 9 stands at CARD). Claim 2,222 us; the parts of a three-row pass (2,791) are all cut by 0.796. The gate's calculation leaves 2,523 us because it books probes a little higher; use 2,222. 12K dropped (951 us).
- merge_gate.py on the commit says "skip": it only looks at commits that touch code. The check of the proof itself is loop.py PROVE/CPU, both passed. card_gate.py was not called (it writes to the pass and refusal lists).
- Deleted builds chat1 (c43ceefb) and chat3 (a2510708): logs and checksums in work/chat/old_builds. chat.sh now defaults to chat5. build_chat4.sh and build_chat5.sh copy from chat3 and cannot be repeated without building it again.
- Tile memory as slots past 16,384 words (work/slots16k, proof chat-slots-1m, NOT BUILT): 28 full + 192 small slots per card fit. MEASURED with nearly the same slots: 3,517 us per step at 1M, but 693 at 256K and 1,081 at 12K, since the unused K/V memory is lent there already. Above 1,000 us after 0.641 only from about 770,000 words on.
  Gate: refuses 3,517 (the block holds 2,041 us at three rows in its trace). The chat reads six words a step past 16,384: about 5.5 hours to 770,000 words, and VJ_CHAT_STATE ends at 16,384, so no card run of 300 s reaches the place.
- READ, not tested: Cache::reserve_context only ever takes lent K/V slots away. A new chat in the same load after a long one keeps the few slots of the long one.
- If it is built: Cache and Links are made before the tile buffers exist, so both need room for later entries (Links has a fixed number of fences, Cache a vector whose addresses must not move); open and close at a boundary without leases, wait for copies under way, mark shards[] empty after taking back.

## 26 Dec, midday: repair of the audit of ed3ee580 (b380ba7b on iq1m/merge-dec2, build b/dec3b, worktree b/dec3; dec2 and dec2b unchanged)
- flowsw::blocked() (core/ds41_iq1m_switch_needs.hpp) is the one place that knows what the environment takes away from the engine; decode_masks() asks it, so --spec, --chat and the repeat check refuse before the cards.
  VJ_IQ_PLANAR_Q1=1 switches gu1q, m6z, flat off (READ: m6_step.hpp 1323, 1342; gurowsq1 sits behind m6z). VJ_IQ_EXPERT_ORDER=0: single experts go to the one-row kernel (use_hybrid), gudeal has nothing to replace. "staging" has no gudeal and still runs with it.
- repeat() runs with the switches of a pass. Its set 0 has no expert order: gudeal is taken out there and the line says so.
- test_spec_pass: the row counts of a real pass depend on the clock (failed once under load); verify() is now also called directly with 1 to 6 rows.
- Any start check cuts lines out of main(): keep the arm check on ONE line that ends with "wanted|=x.m1|x.m6; } }" (tests/spec_start_cut.sh).
- Logs and scripts: work/dec3/ (lists.log, check.log, plant.log, plant_last.log).

## 26 Dec: kern1m_a, KEPT, +45.9 % on the same text (40.0 to 52.0), bits equal
- Not to be compared with the forecast of +8.7 %: the base lacked idxbatch, idxsplit20, idxsplitlow, longchain. LEARN of cycle 9 has "nan" as forecast so that nobody makes a ratio of it. Split by rows: dec2/kern1m_parts.py.
- The old arm's replay at token 99: "NOT REPRODUCED" because the second plain replay (one row, same words) had other bits than the first from step 65 on and another word at 99. Not the grouping of steps: both have one row per step.
  First case in 48 A/B pairs of all logs. Same kind as the odd plain arm of long3_m12k (clrace3 NOTES, cause never found). Cause open.
- kernels.sh: reads the log where card.sh writes it (work/cards) and stops with card.sh's own code when the run failed.

## 26 Dec, afternoon: the replay that did not repeat (logs and CPU only)
- Replays log no steps (READ, replay() in iq_spec_decode.hpp): of plain A and B only the rests, the words and "first other row 65" exist. RAM experts, waits, Engram, run delay, card, time of step 65: NOT RECORDED.
- plain_series.py (work/odd): RAM experts and Engram bytes per step of every timed plain pass. The timed pass of kern1m_a equals four other programs in 191 of 191 steps (2,014 RAM experts each). So B is the odd one, not A.
- B's words equal A's up to 98 although the bits differ from 65 on; at 99 the plain margin is only 0.0366 (slots1m). One wrong output row cannot do that: the error stays in the state, as in long3 (first RAM count 30, word 121).
- 48 pairs by the switches of plain: old one-row switches 13 pairs, 1 odd (at 1M 3 pairs, 1 odd); with the four long switches 35 pairs, 0 odd (at 1M 20). No proof: 13/48 = 0.27 by chance.
- Hand-overs of the old step (path_check, CPU): at 1,047,806 to 1,047,808 the index picks and new K/V rows do NOT go through host memory with the flag elsewhere; at 12,480 they do. If both events have one cause, clrace3's main
  suspect (A, B) is out. Common to both and also in ship: C (state_prepare, post_y into cards 1 and 2: 240), E (sums and Engram parts of layers 1 and 14: 8), D (host reads). Only in the old 1M step: three-card scan parts of 1.4 MB, 7 + 8 pairs of expert sums.
- flagpeer closes C, flagbeside closes E, A, B. Neither alone closes everything both events share.
- The step 65 is position 1,047,808 = 0 mod 128, where the window ring begins again (chance 1/128). long3 differs before its own such step, so this is not common to both.
- Row checksum of 517 KB: 146 to 162 us on one core (measured on the CPU). StepProbe: 28.7 us per step (hunt logs).

## 26 Dec, afternoon: VJ_SPEC_PROBE=1 (branch iq1m/clctx-probe on 9fa4a7b0, worktree b/probe, build b/probeb, scripts work/probe/)
- tools/iq_spec_watch.hpp: every plain timed pass and every replay is compared step by step with an earlier pass of the same words, steps and switches. First difference: step, layer, quantity, part of the step; then all three cards read back. Drafted timed passes have no probe.
- The card is named only for rows that STAY on a card (windows, K/V, keys). Attention share, expert sum, picks copy on cards 1 and 2: named as a part of the step, "any card". That needs a change in core/.
- The window row has 8 bits: a small error of the experts of layer l passes it and first shows as "layer l+1 router". The line therefore names the experts in front too.
- The first pass is the reference. If IT is the odd one, all later ones say DIFFERS at the same step: look at who agrees with whom.
- No launch more: the lists are byte-identical (24 cases, work/probe/lists.log). But the host sums between the launches (28.7 us per one-row step in the hunt logs): the timing between host and cards shifts, a race can hide or show.
- Put the variable into the command itself (score.sh: cmd=...), so that the run and its log carry it.

## 26 Dec: audit of merge-stack1 (48860f06)
AUDIT-STACK1.md, tests in audit_s1/. PASS with F1 (no memory verdict in HUNT / no-draft routes), F2 (end line untested), F3 (empty slots at the end of the queue). 176,128 bytes on card 0 = one per opened text, source open.
- 26 Dec, second look at 94e42954: PASS; r2_read.py reads a log without "peak memory C" as OPEN instead of FAIL (None), one-word repair, before R2. AUDIT-STACK1.md, second part.

## 26 Dec: a chat keeps its state on the disk (branch iq1m/clctx-chatsave 6e253e14 on 94e42954, worktree b/chatsave, build b/chatsavef, scripts work/chatsave/)
- tools/iq_chat_save.hpp: VJ_CHAT_SAVE=N:FILE.chat, going on with VJ_CHAT_STATE=N:FILE.chat. FILE.chat.rows only grows (890 B per word), FILE.chat (10.6 MB + 4 B per word) is new each time, read back, renamed. In the old state file were missing: rows of the draft model (7.9 MB), the words, the last word of the answer, model, placement.
- MEASURED with the real KeptState on /srv/dev-bulk: whole 260,143 words 243 MB 1.1 s, 1,045,551 words 945 MB 4.1 s; 2,001 words more at 1M 16.6 MB 0.13 s; load at 1M 2.4 s. While other lanes wrote, the old whole file took 21.8 s at 1M.
- Rule: iq_chat_save_read.py (bit for bit, answers without drafts). On stand-ins equal for 8 length sets; 16 planted faults caught (mut.sh). On the cards: not run yet, save.sh one / two / read.
- Tests that fsync belong in /dev/shm: on the busy drive the same test took over 110 s instead of 12.
- An interrupted FIRST save leaves FILE.chat.rows alone: the next start refuses the name, remove it by hand.

## 26 Dec: chat save after clprefill's audit (4d403646 on 6e253e14, build b/chatsavef2)
- Reader: exactly one "prefill comparison PASS" per log, no FAIL / FATAL / GPU FAULT / NOT SAVED; save.sh read asks CARD-LOG.tsv for rc=0 of both and removes only files with the mark of these two logs.
- FILE.chat, .rows, .part: exclusive, links not followed; a .part is replaced only with the mark of the chat. An EMPTY or very short .part of a kill right after its creation is not provably ours: refused by name.
- Failed save: NOT SAVED, next message tries again, error at the end. A first save that fails removes its .rows. 40 GB free by default.
- Several chats per run (1:A.chat;2:B.chat); VJ_CHAT_SAVE_CHECK=2 = with drafts. The state check of a chat from its own file reads the whole text from the first word on.
- test_chat_save 209, mut.sh 28 of 29 planted faults; the 29th (foreign list appears late) has two guards, with both off it is caught. AUDIT-SCORE.md: 6c8f7534 PASS.

## 26 Dec: chat save, final code for the card run: 7381bece (build b/chatsavef3; chatsavef and f2 deleted)
- 872954c2 = clprefill's second look: takes over the new list as soon as the rename has worked; device, inode and mark are compared before cut, rename and removal. 098b351a = merge of e75de995. 7381bece = memory rule in the reader.
- save.sh read: CARD-LOG.tsv says /srv/dev/projects, realpath $MNT/coding/projects. Now tested with the real lines and logs of ms1_r1 and ms1_r2.
- Memory rule from the SECOND text on: chat 1 has no drafts, chat 2 is the first with drafts and may open its own buffers. So part one has four texts, part two asks once more behind the state check.
- "FAIL" in a good real log: only SPEC-EQUAL lines of --spec, none in a chat (ms1_r1).
- Word 159 of chat a1: nothing in clrace3's notes or ms1/, left out.
- 34 of 34 planted faults caught (mut.sh).
- 26 Dec, saved chats at 1M, prepared, NOT run on cards: chatsave/save1m.sh (one, two, three, read), rule in chatsave/save1m_read.py (65 planted faults refused), program chatsavef3 unchanged. Room behind p1m: 1,024 words, the three parts need at most about 790. CPU, real file code and drive, p1m.state (chatsave/filetime.cpp): first save 947.1 MB 4.3 s, 124 words more 14.9 MB 0.12 s, load 2.3 s from the drive, 0.35 s from memory. The KL check is in part one (kept state p1m); a chat loaded from a .chat file can only be checked from word 0, impossible at 1M, so part two is tied to it by equal bits.

## 26 Dec, evening: expert slots of a chat (branch iq1m/clctx-chatslots 078823f1 on 746a6dad, worktree b/chatslots, build b/chatslotsf2 (clean from 078823f1; iq equal byte for byte with the deleted chatslotsf), scripts work/chatslots/, proof chat-auto-1m)
- VJ_IQ_CACHE_SLOTS=auto is allowed for --chat, off unless named; with VJ_IQ_CACHE_SPLIT=48:2498560 140 slots (48 full + 92 small). Reserve 756 MB = tiles 542.0, all else 130.5 (MEASURED at most 129.5 in seven chat runs), 64 MiB, 16 MiB. DERIVED lowest free 87.7 MB.
- 64 full slots are too many for this memory: 48 is the best split (SIMULATED, forecast.log). The card limit decides here, not the 1 GiB of the runtime (block 33,063,698,432, runtime takes 33,216,790,528).
- Forecast 3.1 to 3.8 ms per draft step at 1M, claimed 2,040 us (block of the gate model), gate leaves 1,307. chat-slots-1m was refused for exactly that: 3,517 claimed, 2,041 in the block, not for its value at 1M.
- Lending the tile buffers past 16,384 words on top: 0.76 to 0.93 ms, after 0.641 0.49 to 0.60: below 1,000 us, NOT built. Memory of the 188-slot runs: waits.py (four places of real prose, same mix of rows).
- Not run on the cards. chatslots.sh s36, auto, auto, s36, then read.
- cs1_s36 (17:27): complete, PASS, rc=90 only from the "active" text of the proof, which the s36 arm never prints. New text: SPEC-SLOTS line with 36 or 140 per card. The arm itself is checked by number in chatslots.sh (dry run before, log behind the run) and in the reader. Kept as log 1; the reader names the exception and accepts no other rc=90.
- AUDIT-LOOK.md: 33a1c9d1 of clprefill, NOT YET (end of step taken after the interrupt read, about 1 ms; host stop before the first look counts as late write).
- AUDIT-LOOK.md, second look: c1ce0d9b, read.py, look.py PASS; lists of look2 36 of 36 (their log).
## 26 Dec: iq1m/clctx-merge4, next candidate for staging (folder merge4/)
- On 746a6dad, one merge each: 6c19ce35 (7d155809), 32d6f026 (c2f731ec), c1ce0d9b (c0425ca1), 078823f1 last (42f812a1). Builds: merge4f = 42f812a1, merge4n = c0425ca1 (without the slots, if the measurement refuses them). Scripts: build.sh SOURCE BUILD, check.sh, noslots.sh, lists.sh, start.sh --cpu; card check: look.sh of clprefill with BUILD=merge4f, reader hostcpus_read.py.
- marginf = 746a6dad belongs to clrace3's stack1c (links): do not delete. I deleted it once by mistake and rebuilt it; stack1c links again to its iq byte for byte.
- build.sh now refuses a source that changes during the build (stack1m was switched to another branch under my first build).
- My compile ran on 0-8,12-20 from 17:48:15.8, during the last 57 s of look1m (end of the stamped pn1m pass, all of p1m).
- 80c44c27 on iq1m/clctx-merge4: 140 auto slots + p8 as default of --chat (exactly the measured set, together or not at all), VJ_SPEC_STACK=off = as before. Build merge4d; merge4f = the same without the default. All checks PASS (merge4/check.log, start.log, look.log). Card check: start.sh default (reader chatdefault_read.py) and look.sh with BUILD=merge4d (reader hostcpus_read.py).
- Price of the default: messages are read with normal math (1,200 words: 321 to 328 words/s in cs/ms1 logs, against 547 to 603 with the 8-bit bundle in chat4win and chatlong, other builds).
- merge4/noslots-1.log: test_fixed_steps failed once on its limit of 5 us a step while other tests ran; 50 repeats and the full second run pass.
- Order changed: no step back in reading speed. 80c44c27 (kept as branch iq1m/clctx-chatp8, build merge4d) replaced by 0ea964d5 on iq1m/clctx-merge4: slots only, matrices as before. Build merge4e, proof chat-slots92-1m (merge4/proof92.py), checks check92.sh, start92.sh, reader chatfast_read.py. Not run on the cards.
- 140 slots do not fit beside the 8-bit reading: its Engram matrices take 144,179,200 bytes per card, so card 0/1/2 would have -54.7/-39.0/-39.0 MB left (DERIVED from cs3_auto, limit 31.5 GiB). Same reserve rule: 82 slots with 48 full, 92 with 36 full (merge4/sweep91b.log); 87.9/103.6/103.6 MB left.
- 36 full + 56 small is the best split at that size (simulated MB per step 89.1 -> 44.2; 48+34 58.1; other small sizes worse). 36 full is also the lower limit: reading holds two groups of 18 experts at a time (tile.hpp:1116, 1247, 1305).
- Forecast 2,483 to 3,054 us less waiting a step behind 1M; the same method was 1.8 times too high for 140 slots (1,792 and 2,039 MEASURED), scaled about 1,540.
- 8-bit reading is the default of --chat in 746a6dad (tools/iq_chat_run.hpp:216, core/ds41_iq1m_prompt_math.hpp plan()), whole context up to 4,096 words. The ms1 and cs runs read with normal math only because VJ_IQ_DENSE_P8=1 was named.
- Idea, not built: the Engram matrices of the 8-bit reading are only needed while the context has at most 4,096 words, when the K/V area is almost empty; kept there they would leave room for 140 slots with fast reading.
- check92.log RESULT PASS (check92-1/-2.log: two wrong expectations of mine about VJ_IQ_DENSE_P8=2 and 3, both are refused as in the older builds). Call: VJ_LANE=main bash merge4/start92.sh default chatfast1 -p chat-slots92-1m
- Order of the coordinator: a claim never lies above the own estimate. Proof chat-slots92-1m now claims 1,540 us (ac21ef84), range 1,400 to 1,700 in refuted_if. Credit 987 us, limit 1,000. card_gate.py clctx (19:14:43) refused first for the missing loop steps; the limit comes behind that. Nothing worked around, the coordinator decides.
- Correction: the call must run as lane clctx (the proof is committed in clctx/src), not VJ_LANE=main.
- Audit request for 0ea964d5 and merge4: clrace3/work/INBOX.md.
- Engram matrices of the 8-bit reading inside the K/V area: NONE, not built. 140 instead of 92 slots brings 350 to 398 us a step at 1M (measured pairs x (0.877-0.706)/0.877), limit 1,000. Room: all four (144.2 MB) fit behind the first 548,000 rows of the layer 20 plane (302 MB, 288 bytes a row).
- merge4/*.sh now run through free.py (copy of clprefill's): they stand still for the whole length of a card run. Tests use timeout --foreground, otherwise they would leave the group that is stopped.
- Cycle 10 closed (CARD cs4_s36, LEARN 3435 / 1916). Cause, DERIVED at the same mix: 4,377 us wait with 36 slots, not 5,506 as in the forecast's run, and 44 % of it saved, not 56 % (RAM experts 16.5 to 8.7, simulated 30.7 to 11.6).
- Entry chat-auto-1m added to gate/math_engine/catalogs/STEP_HISTORY.json by order of the coordinator (before: STEP_HISTORY.json.bak-chatauto1m). Class kernel 0.6409 to 0.5939 for ALL lanes; chat-slots92-1m 987 to 859 us (0.558 for its own operation), merge4/discount.py.
- Cycle 11: MEASURE, RANK, LOOKUP entered; PROVE refused (859 us left), so CPU cannot be entered. Not dropped, nothing submitted.
- Message past 4,096 words: fourth chat b1,b2 in the prepared run, no second load; dry run rc 0. chatfast_read.py is fixed on three chats: a wrapper has to take the lines of chat 4 out before its rules and judge them apart.
- Step history: entry chat-auto-1m now in its own class "placement" (0.558, one entry); kernel class back to 0.6409. Over 480 different proof files only the seven slot proofs changed: chat-auto-1m 1307 to 1138, chat-slots-1m 2254 to 1962, chat-slots92-1m 987 to 859, combined-1m 3400 to 3239, slots-1m 1166 to 1015, slots-auto-1m 891 to 775, slots-two-1m 1237 to 1077. No other project reads the file: hy41-flash has its own copy, /srv/dev/projects/irongate uses only general and kernel_model. merge4/placement.diff.
- start92.sh: fourth chat b1,b2, reader chatfast4_read.py (PASS, FAIL, NOT TESTED = exit 3), checksums readers.sha256 are checked before anything is submitted. Not submitted; cycle 11 stays at PROVE.

## 26 Dec: audit of clprefill's loop guard fc5ba07d and plan section 12: PASS (AUDIT-RECORD2.md)
- One P2: fit.py base prints draft scores of the unseen texts before the final judgement. Five P3. Entry in clprefill's INBOX. Scripts in recaudit2 (T/recaudit2).

## 26 Dec: 92-slot chat run parked by the user, 26 Dec
- Cycle 11 stays at PROVE: parked by the user, 26 Dec, behind the draft training; kernel work paused until its first result. No DROP. loop.py has no command for a note, so it stands here.
- chatfast1 is not submitted. Kept as they are: build merge4e (0ea964d5), W/merge4 (start92.sh, readers, readers.sha256), proof chat-slots92-1m.
- To go on, only after a new order: `bash W/merge4/start92.sh default chatfast1 -p chat-slots92-1m`, lane clctx.
