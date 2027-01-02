# Audit of iq1m/clctx-ship d9ee26a2 (26 Dec, clrace3)
Own worktree and own builds (-O1) of d9ee26a2, staging aefa3c7f and clctx-all 98a2c37b. CPU only: no card run, so no logits and no speed were measured here. The module files are clctx's ship1/mod, read only.
Scripts and logs: work/audit_ship/.

## P0 blockers
1. **VJ_SPEC_OPT_M6 is ignored in the draft loop whenever VJ_SPEC_OPT_M1 is set** (added 26 Dec after the run slots1m; the first version of this audit said PASS and was wrong). tools/iq_spec_decode.hpp:330, `(em1 && parse(em1,m1)) || (em6 && parse(em6,m6))`: the second half is never read, so two to six rows keep VJ_FLOW_OPT plus the extras of the arm. With ship-row1 and ship-rows set, ship-rows never runs in the draft loop: no long index, csarows or p8 there except as extras of an arm. Results stay right, speed does not: at 1,047,744 slots1m lost 7.4 / 10.2 / 11.9 / 14.5 / 18.9 ms per step at 2 to 6 rows. Missed because the lists here got their mask directly and the dry run asks spec_masks(), which parses both rightly. Repair: 774ffb4f (iq1m/clrace3-slots), applies cleanly here, its test passes on this branch.

## P1 serious
None.

## P2 small
1. **The kernel source no longer builds staging's four BF16 prompt modules.** 232 of the 235 modules are registered under their name; rebuilt from this commit, 228 are byte-equal. vj_ds41_tile_bf16_{512,1280,5120,5120_k8} differ. Cause: the new helper row_at() in vj_ds41_iq1m_tile_gemm.hip also changes the BF16 code. For 1280 and 5120 the staging source gives exactly the shipped file (the other two were not built from staging). Opcode counts differ by one s_and_b32; the rebuilt files pass the module gate. ship1/mod holds staging's files, so the prompt is unchanged today; a fresh build would run code no card has run. Fix: keep the old expression for the other types, or keep staging's four files.
2. **With no decode switch at all, every step has 4 more launches than staging:** 64 zero bytes to cards 1 and 2, twice each, with a wait (clear_peer_flags in flow_m6_begin, kfd_backend.cpp:2458). Sums and order are otherwise equal. Today's and the long switch sets have 0 extra in the step looked at. Inherited from clctx-all. clctx's same_math.py leaves copies out, so cpu.log does not show it.
3. **The draft model's defaults are clctx-all's, not staging's** (READ): split attention, joined launches, U4 products and the late commit are on unless VJ_DSPARK_{ATTN,LAUNCH,U4,COMMIT}_OLD is set (ds41_dspark_body.hpp:154-159, 496). Only the --spec tool uses it, and the draft does not decide which word is accepted. It follows "decode as clctx-all" and breaks the letter of "no default differs from staging"; the notes say only "all decode switches off".
4. VJ_IQ_DENSE_P8 with an unknown value (4, 01, yes) silently means "off". A misspelled flow switch stops the program.
5. ship-rows given for one row and ship-row1 for several rows is accepted (dry run rc=0). Harmless in the one case run: at 1,200, one row, the rows mask gives the same launches as today's six-row mask.
6. TileStep::step() called directly with 8-bit masks on p8 matrices is refused only after 62 launches. The engine's way, read(), refuses before the first. Only the measuring tool calls step() directly.
7. The static_assert does not notice when csarows is missing from ship-rows (own mutant); three other mutants are stopped.
8. vj_ds41_iq1m_prepare_pf and _post_y_pf are in ship1/mod but have no entry of that name in the manifest. Only switch flagpeer uses them; it is in neither set.
9. The key of prebuilt launches changes at 262,000 for six rows even with csarows off: they are built once more there. Only the epoch words of mixpair_m6 differ from staging in that step.
10. Notes: "all1b: all rules hold" leaves out that the run ended with rc=90 (its text 'IDXSCAN active rows=3' was missing; the print was repaired later), which COMMON.md counts as "no result". all1b ran csarows + p8 + idxscan WITHOUT the four expert switches, p8 as second copy (=2). I found no card log with ship-rows or its mask: the full set has no card run yet.

## Requirement by requirement
| Requirement | Result |
|---|---|
| Prompt as staging | One test source over both engines, every argument word (addresses by order): default way 1,222,041 lines and 15 dumps with 402,516 lines, byte-identical |
| Decode as clctx-all | 1 to 6 rows at 1,200, 12,480, 262,200, 1,047,920 and around 262,000; none, today, long, ship, ship on p8: all byte-identical; order, lost and bounds checks pass |
| Decode against staging | None, today, long, 84 lists: same launches and arguments, except P2 no. 2 and no. 9 |
| Switches off by default | Mask without environment is 0; VJ_SPEC_OPT_* empty takes that mask |
| ship-row1 | 0x7422000df597ffa = today's set + idxbatch, idxsplit20, idxsplitlow, longchain, idxscan. No expert bit, csarows or p8 |
| ship-rows | 0x476228125f5b5ffa = today's set + the same five + csarows, gudeal, downtoks, downtyped, gurowsq1. No p8, no longsum. unionorder is already in both of today's sets |
| csarows at six rows | Launch lists: 0 at 261,996 / 261,998 / 261,999, 114 at 262,000 / 262,001 / 262,200; at 2 to 5 rows 114 everywhere. The draft tool has the same limit (READ) |
| p8 only by VJ_IQ_DENSE_P8 | 0 p8 launches with ship masks and the setting off, 360 per step with =1. Switch densep8 is for measuring and needs =2 or =3 |
| Prompt on p8 refused | read(): 5 cases, 0 launches before the refusal, for =1 and =3 |

## Inputs that must fail
- ship-rowz: refused before the cards (rc=2), also by VJ_FLOW_OPT (abort). Seven other wrong names, r64 among them, refused.
- Folder without gu_deal, or without dense_p8 when =1: refused before the cards. Folder without one tile p8 module: test stops.
- Arm 141 with =1: refused before the cards (needs =3). Arms 41, 44, 45, and 141 with =3: dry run passes.
- Refusal taken out of read() (mutant): the ship test fails, 60 launches seen.

## Numbers of clctx against raw logs
- 15 dumps, 144 lists, 72 staging lists (71 + 1 FAIL): right. The FAIL (1,047,920, one row, long) is the recorder: with one recorder both sides are equal in every argument.
- pays.log and twocopies.log: rerun, identical. 1,211,105,280 bytes = 40 x 30,277,632: right. left.log, first block: its lists are deleted; made again, all 60 lines equal. Second block (prose2 build) not repeated.
- 235 modules pass the gate, 335 kernels pass the address check: repeated. 43 prompts, 276,480 slots, 9 refusals, 42,502 products: repeated.
- all1b mix 29.01 to 24.90 and 30.37 to 25.17: right with clctx's read.py on the raw log; see P2 no. 10.
- dry_ship.log: 130,393,856 bytes left, repeated. It tests arm 41 only; the others are above.
- test_iq_prefill_rollback did not compile at 9d4a084d; at d9ee26a2 it passes, as do 15 other engine tests. ship1 was built from 9d4a084d; the difference is that one test file.

VERDICT: FAIL (until 774ffb4f is in)

# Audit of iq1m/clctx-chat 3c51e9c6, build chat2 (26 Dec, clrace3)
CPU only by me; card numbers are read from the raw log main/work/cards/chat2.log (finished, rc=1). Line numbers are those of 3c51e9c6. The ship tree has since moved to a2510708 (measuring aid VJ_CHAT_LAYOUT, build chat3): not audited.
Scripts and logs: work/audit_chat/ (repairs.sh, dry.py, pre.py, km.py). MEASURED = I ran it or it stands in the raw log. READ = from the code only.

## P0 blockers
None found.

## P1 serious
1. **chat2 failed one of its own rules, fixed before the run.** tools/iq_chat_run.hpp:134. MEASURED: the rows given to the draft model after tiles with normal math lie 1.81e-01 from those after six words a step, limit 5e-02 (worst single row 8.2e-01; 8-bit bundle 2.65e-01, no limit). The program ends "prefill comparison FAIL a rule of the chat checks failed", rc=1.
   Against a wrong row or place: handover bit-equal in both cases, same first word and same first five draft words, state after three messages KL 0.00073 and 0.00280 nats (limit 0.15). The rows only feed the draft model, which cannot change an accepted word.
   Not shown: that 18 % is ordinary rounding. Nobody has measured how far these rows move for one-word against six-word steps or for a one-bit nudge. That number decides; the limit must not be moved without it.

## P2 small
1. **No time check inside a message.** iq_chat_run.hpp:141 looks at the clock only before a message. Once the whole context passes 16,384 words (line 145) every message, even a short one, is read six words a step. MEASURED for 1,200 words: 30.8 s (39 words/s, 23.5 s of it cooling pauses) and 12.3 s in the check. DERIVED: 20,000 words take 200 to 510 s, so the 300 s limit of the card run can end the program in the middle of a step. chat.sh has no such message.
2. **Wrong settings found only after about 74 s of loading.** Dry run rc=0 (MEASURED) with: draft model files missing, Engram files missing, VJ_SPEC_LONG_END=abc (atof gives 0, so no message has time; line 108), VJ_IQ_PROMPT8=2 (refused at the first message, READ). preflight.py also passes the missing draft and Engram paths: it follows only variables that name kernel folders.
3. VJ_SPEC_OPT_M1 and _M6 both unset is accepted; all widths then run VJ_FLOW_OPT without a word (iq_spec_decode.hpp:199, 212). chat.sh sets both and read_chat.py checks the masks.
4. Answer of length 0 (first word = end of answer): state right (READ), but report() and the table divide by 0 words and steps (iq_spec_decode.hpp:489-498, iq_chat_run.hpp:151-152): nan or inf in the log.
5. The draft windows are compared only for the first message at place 0 (iq_chat_run.hpp:115-135). The state check of a chat (158-164) compares the main model's words, not the windows. After later messages the only evidence is that drafts are still accepted (2.0 to 2.8 words per step).
6. "39 words/s" for six words a step contains the pauses; without them it is about 165 words/s (DERIVED: 1,200 / (30.76 - 23.5) s). It must not be quoted as the speed-up of the tiles.
7. The first answer after the bundle (chat 1) and after six words a step (chat 3) differ from word 75 on (index from 0). Different prompt math, so allowed; the gap at that word was not looked at, and read_chat.py does not mention it.

## 1. The real path, step by step
| Step | Reached by |
|---|---|
| Environment, texts, masks, matrices form, kernel files, plan, tile buffer size | dry run of the real chat2/iq (CPU) |
| Masks to launches, 1 to 6 rows | test_chat_masks with chat.sh's variables (CPU, stand-in device) |
| Queues, backend chain, tile buffers, first uploads | start cut out of the tool (CPU, stand-in device) |
| Loading, 36 slots, draft model, tile buffers mapped with running queues | chat2 only |
| chat(): tiles, answer with drafts, tiles again, at 1,399, 1,900, 3,099, 4,600 and across 4,096 | chat2 only |

**Reached by NO check, neither CPU nor card:**
- the p8 form in a real chat (chat2 ran the normal form; only its dry run and start are covered);
- a context that crosses 16,384 words, in a message or in an answer, and a message ending exactly there;
- a one-word message, and an answer of length 0, inside chat();
- any error in the middle of a chat (list in part 2);
- chat() on the CPU at all: no test calls it, read_tiles, read_six or write_on. The parts are tested with cursor and key planes set by hand;
- tiles after an answer whose LAST step undid drafts, as a case of its own (chat2 surely undid drafts, but no check names this case);
- the time limits, and ChatArm putting the settings back.

## 2. The two repairs, and errors in the middle
| Input | New | Old line put back |
|---|---|---|
| 774ffb4f, masks as iq --chat sets them | PASS, 36 of 36 | FAIL "switches of the pass are not the wanted ones" |
| 774ffb4f, test_spec_masks | ALL PASS | FAIL: M1+M6 set, M1 misspelled, M6 misspelled, engram of an arm, two long chains |
| 3c51e9c6, start, normal and p8 | PASS, 3 cards active, 0 refused | FAIL "failed to zero rank workspace counters ... no compute queue is active", as in chat1 |

All MEASURED on the CPU. Errors in the middle, all READ, none run:
- Upload or launch refused: verify fails, finish(0), chat() returns, no further message; wait_idle on three cards, tiles closed only if idle, rc=1 with the cause. Clear stop.
- Tile broken off: the cursor stays invalid (tile.hpp:456-457), every later step refuses. Clear stop.
- Draft model refuses: same way out, text "| draft: ..." (iq_chat_run.hpp:148). Clear stop; it does NOT go on without drafts.
- Over 16,384 words: no error, six words a step (P2 no. 1). read() itself refuses before its first tile (tile.hpp:589-590).
- After a failed read_tiles the Engram reader can still point at a local object (iq_chat_run.hpp:53-57, way out at plan()). The program ends there, so harmless today; a server that goes on would not be.

## 3. State between messages
- Undone drafts: only kept rows reach the windows; place and history are compared after every step (READ). chat2: state PASS after tiles, drafts, tiles, drafts, tiles, in both chats (MEASURED).
- Draft windows: test_prompt_tail passes in clctx's log for chat2; on the card only the first message (P2 no. 5).
- Engram: fresh reader per message, old one put back after it (READ); no separate check, a wrong row would show in the state check.
- One-word message: becomes 2 new rows after a cut or ended answer (READ). Tile border: test_iq_tile_bounds covers the lengths in the engine, not in chat().

## 4. The ten P2 of last time
| No. | State |
|---|---|
| 1 BF16 modules | DONE. Rebuilt by me from 3c51e9c6: 232 of 232 registered modules byte-equal to chat2/mod |
| 2 four extra uploads | DONE. Only with flagpeer now (READ); 72 comparisons with 0 differing copies in cpu_chat2.log |
| 3 draft model defaults | OPEN by decision (stays on, noted for the user) |
| 4 VJ_IQ_DENSE_P8 = 4, 01, yes | DONE, rc=2 before the cards |
| 5 swapped sets | DONE, rc=2 before the cards |
| 6 step() with 8-bit on p8 | OPEN, harmless: --chat goes through read(), which refuses first |
| 7 static_assert without csarows | OPEN in the header (my mutant still compiles), but test_chat_masks now fails on it |
| 8 prepare_pf, post_y_pf not registered | OPEN, only flagpeer |
| 9 prebuilt launches made again at 262,000 | OPEN, costs one build of them |
| 10 notes on all1b, no card run of ship-rows | DONE. Notes corrected; chat2 ran both full masks in all seven answers |

## 5. Inputs that must fail
Refused before the cards (MEASURED, dry.log, dry2.log): p8 = 3, 4, 01, yes; p8 = 2 (does not fit); misspelled M6; swapped sets; flow path off; unknown, empty, too short or out-of-vocabulary message; VJ_CHAT_READ=tiles; no VJ_CHAT; draft kernels missing; folder without gu_deal; answer of 7 words; 57 slots. Both old lines and the csarows mutant fail too. Wrongly accepted: P2 no. 2.

## 6. Raw log of chat2 against read_chat.py
All seven table lines, the masks (0x7422000df597ffa / 0x476228125f5b5ffa) and both state checks agree. Written: 100.6, 101.7, 104.7 | 105.8, 88.9, 94.3 | 102.4 tok/s; whole chats 102.2, 95.9, 102.4. Read: 598, 367, 134 | 603, 290, 58 | 39 words/s, Engram from disk included. read_chat.py says RESULT FAIL, rightly.

VERDICT: FAIL (rule 2 of chat2 is broken and unexplained; no P0, both repairs hold. PASS for the normal form up to 16,384 words once the spread of these rows between ordinary step widths, or under a one-bit nudge, is shown to be as large as 18 %)

# Addendum: chat3 and the P1 of clctx-chat (26 Dec, clrace3)
Raw log main/work/cards/chat3.log (rc=0), rule in tools/iq_chat_layout.hpp a2510708 (committed 06:28, run ended 06:59). Own scripts: audit_chat/layout.py (does not use clctx's code), layout_faults.cpp + .log.
1. **Verdict recalculated: ORDINARY.** From the row lines, weighted with the only lengths in the log (layer 39), so approximate: one word 0.219, three 0.179, tiles 0.207, bundle 0.287 (printed 0.2226, 0.1815, 0.2139, 0.2938). Own row and layer nearest in both texts.
   How firm: a1 alone ORDINARY (0.1707 against 0.2222), b1 alone UNDECIDED (0.2488 against 0.2230, 1.12 times). Rows drawn again 4,000 times: 78 % ORDINARY, 22 % UNDECIDED, never FAULT. The tiles' distance on a1 was known from chat2 before the rule was written; b2 is missing for lack of time.
   Independent of the rule: one word against three words is also 0.217 and 0.205 apart. Any two right ways differ by about 0.2.
2. **The rule finds real faults.** clctx's test repeated: all six cases PASS. My own, with every row's rounding as measured in chat3: all rows shifted and wrong layer FAULT; last 8, 16, 28 rows shifted FAULT; last 1, 2, 4 rows shifted UNDECIDED, which does not pass either; one of four streams missing UNDECIDED.
   Blind spot: all rows 5 % too long stays ORDINARY.
3. **Bundle: 1.32 times one word, UNDECIDED by the same rule** (in 98 % of the redraws, otherwise FAULT). Effect on the draft in chat2: 2.369 +- 0.165 accepted words per step after the bundle (84 steps), 2.457 +- 0.157 after six words a step (81 steps). The difference, 0.09 +- 0.23, cannot be told from zero, and the answers part at word 75.
   First draft: same five words as six words a step in both texts; on b1 the three normal-math ways differ from it. Not a fault; P2, open: one text cannot exclude a loss of up to about 20 %. Needs several texts with fixed answers. No word can become wrong by it.
4. **P1 answered:** 18 % lies within what one and three words a step give (0.18 to 0.22). Rule 2's limit of 5e-02 was wrong, not the tiles.
   Correction to my section above: "PASS up to 16,384 words" went too far. The cards have shown contexts up to about 4,800 words; beyond that only stand-ins (next section).

VERDICT clctx-chat 3c51e9c6: PASS (normal form, shown on the cards up to about 4,800 words; bundle's effect on the draft open as P2)

# Audit of iq1m/clctx-chat4 279db52d, build chat4 (26 Dec, clrace3)
CPU only. Own build and run of test_chat_run: 343 passed, 0 failed. 19 changes planted one at a time by audit_chat/chat4_faults.py (log beside it). chat4win ended while I wrote this (rc=0); it is judged below from the raw log.

## P0
None found.

## P1
1. **The refuted limit is still in the program.** tools/iq_chat_run.hpp, `fine<=0.05` in the start check. chat4.sh sets VJ_CHAT_CHECK=1 by default, so such a run must end "a rule of the chat checks failed" although all is right, and a real failure gives the same last line. chat4win is not affected (windows.sh sets CHECK=0). Replace it before the next run with the check on.

## P2
1. **test_chat_run never has two chats in one program.** Two planted faults pass it: text of the first chat kept, state of the first chat kept. My version with two chats (own_chats.cpp, made by the script, 41 checks) finds both and passes on 279db52d, so the code is right and the test is short. chat2 also ran several chats with a right state.
2. Not noticed: bundle silently replaced by normal math (slower, not wrong; shown in the table), pinned scales not put back. A third, the wait for the last draft commit taken out of read_tiles, changes nothing, because write_on already waits.
3. The time estimate for six words a step (10.2 ms per word) leaves out the heat pauses; chat2 needed 25.6 ms with them. A long message can be accepted and then cut off. It stops cleanly, but the time is lost.
4. The dry run accepts VJ_CHAT_CHECK=1 with a first message outside 128 to 4,096 words; that is refused only after loading.
5. The place rule for windows (blocks of eight) was never tried on real rows. In chat3 the worst block lay 0.55 (tiles) and 0.72 (bundle) from its own place, neighbours at about 0.97: no false alarm in two texts, but not far off. chat4win: 0 blocks at all four messages.

## My gaps from chat2
| Gap | Now |
|---|---|
| chat(), read_tiles, read_six, write_on on the CPU | CLOSED (real code, stand-ins for cards, models and disk) |
| One-word message, answer of length 0 | CLOSED on stand-ins, no nan or inf |
| Message ending at 16,384, message and answer crossing it | CLOSED on stand-ins; no card run |
| Tiles behind a last step with drafts taken back | CLOSED, 23 cases |
| Errors in the middle | CLOSED for the control flow: card, draft model, disk. Launches really in flight: not covered |
| Time limits | CLOSED |
| Settings put back (ChatArm) | CLOSED except the pinned scales |
| Windows of later messages | CLOSED: stand-ins, and chat4win on the cards at 1,601, 1,733, 4,301 and 4,424 words |
| p8 form in a real chat | OPEN, dry run and start only |
| Real TileStep and draft model at these places | OPEN by design: the stand-ins compute nothing |

## Planted faults
| Fault | test_chat_run |
|---|---|
| Undone draft kept | FAIL, 52 |
| Border 16,384 one lower / one higher | FAIL, 5 / 2 |
| Draft rows of a later message shifted by one | FAIL, 33 |
| Engram word off by one at a message start | FAIL, 38 |
| Engine not reset / draft windows not reset between readings | FAIL, 7 / 7 |
| End of a cut answer not added / last answer word lost | FAIL, 48 / 47 |
| Engram reader of the message left in place | program aborts |
| Clock out of tiles / out of the answer / next message begun after a late one | FAIL, 3 / 3 / 2 |
| Masks for one and more rows exchanged | FAIL, 61 |
| Two chats: text kept / state kept | **PASS, not found** (own test: FAIL, 12 / 6) |
| Commit wait, pinned scales, normal math | PASS, see P2 no. 2 |

## Time checks
Refused before it begins, stopped between two tiles, between two steps, in an answer, in a heat pause: each ends with "not every message had time", at most 0.2 s behind the limit (MEASURED on stand-ins). After a stop inside a tile the context is not used again and the cards are waited for before the tile buffers close (READ). With real launches in flight this has not run.

## Launches with the switches off
core/, ops/, include/ and cmake/ are equal to 3c51e9c6; all 235 modules, backend.o, rest.a and every object except iq_prefill_decode.o are byte-equal to chat2 (MEASURED). In that file the new parts act only with VJ_CHAT_WINDOWS=1 or a time limit, which --spec does not pass (READ). So no launch changes (DERIVED; I recorded no new launch lists).

## Inputs that must fail
Repeated on chat4/iq (dry4.log): missing draft model, missing Engram files, VJ_SPEC_LONG_END=abc, VJ_IQ_PROMPT8=2 and both masks unset are now refused before the cards; chat2 accepted all five. The older refusals still hold; the normal and the p8 command pass.

## chat4win against its raw log
read_windows.py says PASS, rightly. At all four later messages the rows given again produce the draft of the chat bit for bit, and no block lies at another place. Rows against fresh ones: 0.208, 0.070, 0.102, 0.067, all within what chat3 found ordinary.
Read with care: at the last message (4,424) the fresh reading drafts another first word (442 at 0.546 against 7485 at 0.527), although its rows are the nearest of all. No rule covers this. It fits a near tie of the draft model and cannot change an accepted word.
Written 88.2 to 117.7 tok/s over 99 words each; the run makes no speed claim.

VERDICT clctx-chat4 279db52d: PASS (code and run chat4win); P1 (limit 5e-02) to be replaced before the next run with VJ_CHAT_CHECK=1

# Audit of iq1m/merge-dec1 231dd77c, build dec1b (26 Dec, clrace3)
CPU only, read only. Own clean build, own launch recordings, own dry runs and planted faults: work/audit_dec1/.
**I judge my own code here:** slot number and two slot sizes (VJ_IQ_CACHE_SLOTS=auto, VJ_IQ_CACHE_SPLIT, VJ_SPEC_SLOTS, restart()), the M6 repair 774ffb4f, flagpeer/flagbeside, and most of the files compared for them. P1 below sits where my slots code meets the chat.

## P0
None found.

## P1
1. **--chat accepts VJ_IQ_CACHE_SLOTS=auto and then books too little card memory.** tools/iq_prefill_decode.cpp:1022-1025. In 19f52766 the refusal `!is_spec` meant "only --spec"; since the chat branch, is_spec is also true for --chat (line 914). Neither branch alone has the fault, git merged it silently.
   MEASURED (dry run): the chat with auto passes, rc=0, 132 slots (188 with two sizes), 200 MiB booked beside the big block. The same chat with 132 slots given as a number is refused.
   DERIVED: 606 MB are left under the 31.5 GiB limit; the chat books 938 MB by its own rule, 686 MB of it tile buffers (542 MB with p8). The tile check in line 1081 compares with 938 MB, not with what was booked, so it does not notice. The limit is exceeded; whether loading would fail on the cards is not known.
   Not reached by default, by ship-row1/ship-rows or by the combined run. Repair: `if (auto_slots && (!is_spec || is_chat || (...` in line 1024. MEASURED in my copy: chat with auto refused, ordinary chat and --spec with auto unchanged. A dry run "chat with auto must be refused" belongs into the check.

## P2
1. Nothing tests these merged places (planted faults that pass): the same-text check in verify(); report() for a given text (order of the questions, name of the pass); the arm's extra switches in set_pass_masks(). If they are lost for M6 only, pass_masks_ok() stops the pass (READ); if lost in both places, nothing does.
2. The booking in main() is seen by dry runs only, and only when too much is booked. "Everything 200 MiB" passes all of them.
3. A number as switch set may hold bits without a name (40, 55): accepted, and flowsw::text() leaves them out. VJ_IQ_DENSE_R64=1 is ignored without a word since its switch was removed.
4. With all switches off, each card's work area is 151,552 bytes larger than in staging and one host buffer 4,096 bytes. The two normalisations do not show this.
5. The draft model's new way stays on when nothing is set (known, P2 no. 3 of the first audit). Affects --spec and --chat only, never an accepted word.
6. check.log compares the combined run with draft8 by whole output; that can never be equal (235 against 229 modules), so "same output" is never printed. The difference is only that count.
7. test_iq_long_chain "stop" has a 4 s wall clock limit. It failed three times while my programs were being paused, and passed twice alone (2.0 s). A failure there under load says nothing.

## 1. Build and content
MEASURED: 19 of 19 objects and iq byte-equal to my clean build; all five named commits are ancestors; modules equal to chat5's, kernel sources unchanged since. READ (remerge-diff): hand changes only where the commit messages say so. One file is gone, tools/iq_dense_p8_card.cpp (one-card measuring tool, stated). Nothing else lost or added.

## 2. Places decided by git or by hand
| Place | Result |
|---|---|
| Memory: chat alone 938 MB, auto with --spec 200 MiB, rest 900 MB | right |
| Memory: chat with auto | **wrong, P1** |
| iq_spec_decode.hpp, five places | both sides kept, order right (READ); partly untested, P2 no. 1 |
| test_spec_arms | both blocks kept |
| test_iq_long_chain | chat4's rule for down_toks kept; test_chat_masks needs it |

## 3. Launch lists without the normalisations
1 and 6 rows at 1,200 and 1,047,744, MEASURED:
| Comparison | Lines that differ |
|---|---|
| ship and ship on p8 against chat5 | 0, all 8 pairs |
| combined run against draft8 | 24, all signal counters of cards 1 and 2, constant -2: draft8's four flag uploads before the step |
| no switch and today's switches against staging | one host clear of its own flags begins earlier; at one row one 64-byte status word per card lies elsewhere; buffer sizes (P2 no. 4) |
Every difference is explained; the normalisations hide no other.

## 4. Defaults
- MEASURED (25 dry runs): misspelled names are refused in VJ_FLOW_OPT (abort), OPT_M1, OPT_M6, NEW_M1, NEW_M6; swapped sets are refused; M1 alone and M6 alone are accepted. The chat refuses when neither is named.
- MEASURED (test_spec_masks, run by me): both read, together and alone, and in force at 1 to 6 rows. Taking the repair out fails three tests.
- READ: no variable set gives mask 0; early fetch, slot window, guard, lazy commit off; VJ_IQ_WALK and VJ_IQ_SWEEP_SINGLE unset do what staging does. SPEC DIAG prints the masks the pass uses.

## 5. Planted faults: 18, caught 11, missed 7
| Fault | Result |
|---|---|
| Empty answer divides by zero; time limit not marked; window rows not logged | caught, test_chat_run |
| swapped() lost; new_masks() lost; slot list above the slots | caught, test_spec_arms |
| M6 unread when M1 is set | caught, test_chat_run, test_spec_masks, test_spec_start |
| Compute queues not started | caught, the cut for test_spec_start refuses |
| down_toks rule as in staging | caught, test_chat_masks (not by test_iq_long_chain) |
| Chat booked with 900 MB; auto booked like the rest | caught, dry runs |
| Same-text check lost; report() asks steps first; given text printed as a real pass | **missed** |
| Extra switches lost for M6; lost in the pass and its check | **missed** (the log says caught: that is P2 no. 7, the test does not contain this file) |
| Everything booked with 938 MB; everything with 200 MiB | **missed** |

## 6. flagpeer and flagbeside
Both were off in the combined run too: bits 60 and 61 are in none of its masks (READ, combined.sh). Only draft8's four flag uploads before the step are missing here.
Hand-overs whose flag lies in another memory than the data (path_check.py on my lists, MEASURED):
| Rows, place | staging = candidate, today's switches | ship |
|---|---|---|
| 1, 1,200 | 358 of 636 | 358 |
| 6, 1,200 | 992 of 1,972 | 992 |
| 1, 1,047,744 | 344 of 642 | 406 of 704 |
| 6, 1,047,744 | 974 of 1,917 | 912 of 1,944 |
Combined run: same numbers as ship, equal to draft8. Open are:
- queries, window row and y from card 0 into cards 1 and 2 (flag in card 0): flagpeer
- picks, new K/V row and index key through main memory (flag in card 0): flagbeside
- layers 1 and 14: expert sums and Engram parts of cards 1 and 2 into card 0, only the host's "done" behind them: flagbeside
- what the host reads behind card 1's flag
With today's switches this is the same as in staging, kind by kind. **The ship sets at long context are not the same:** the long chain hands index queries and picks over in the same open way at new places. That comes from the chat5 side, not from the merge. No wrong value is known from any of these; they rest on the order of writes and read answers between the cards, which nobody has shown.

## Not covered
No card run: no logits, no speed, no real memory use. Launch lists at two places only; the other places are clctx's 24 comparisons, with the normalisations.

VERDICT: FAIL

# Audit of iq1m/merge-dec2 ed3ee580 (on 231dd77c), 26 Dec
CPU only, no card run, nothing changed in the branch. Scripts and logs: clrace3/work/audit_dec2/ (dry.py, book.sh, faults.py, fix.sh, path.sh). MEASURED = run by me on the CPU.
Build: MEASURED, my 19 objects and `iq` are byte-equal to dec2b; same module set as dec1b.

## Findings
P0: none.
P1-1, requirement (d), three preconditions of the default sets are not refused before the cards (MEASURED, dry runs rc=0; what happens later is READ):
 - VJ_IQ_VERIFY_FLOW unset or 0 with --spec: the start line says NOT IN USE, the program goes on and fails only at the first verify step, after loading the weights (core/ds41_iq1m_prefill_engine.hpp:986). With the switches named, the line does not say NOT IN USE. --chat refuses correctly. Not new in dec2.
 - VJ_CODE_BOTH not 1 (--spec and --chat): codevram is printed as on, but no copy in card memory exists, so the code in main memory runs (kfd_runtime.cpp:2893-2924). Silent. Same numbers expected, other speed. Was so with the old sets too.
 - VJ_IQ_PLANAR=1 (--spec and --chat): gudeal, downtoks and downrows are printed as on and are off (prefill_m6.hpp:871-879). Silent.
P1-2, requirement (b): VJ_SPEC_DRAFT=repeat, and the repeat part of =both, does not use the decode sets. repeat() (iq_spec_decode.hpp:659-672) calls the verify step directly and never sets the switches, so its steps run with VJ_FLOW_OPT, while the new start lines name ship-row1/ship-rows (READ; the lines MEASURED). A repeat check run today would look like proof for the ship sets and would not be. Old behaviour, but the printed line is new.
P2:
 - Arms from 100 on without VJ_SPEC_OPT_M1/_M6: dry rc=0, refused only after the weights and the draft model are loaded (iq_spec_decode.hpp:875).
 - A VJ_FLOW_OPT that is given and not followed is not mentioned; "default ship-row1" is printed clearly. One more line would do.
 - Three test gaps, see Faults.
Repair tried in a copy (fix.sh): refusals for the three preconditions and for arms from 100 on. MEASURED: all five cases then rc=2, the 11 cases of the lane's book script still pass. Not run: the unit tests with it. test_spec_arms, _pass and _masks do not set VJ_CODE_BOTH, so they need it set, or the check belongs into main(). For repeat(): set step_switches() around the step, or refuse; not tried.

## Requirements
(a) Met. MEASURED: chat 938 MB, --spec 900 MB, --spec auto 200 MiB, chat with auto refused, --spec auto with unknown draft size refused. All uses of is_spec in main() READ: no other place takes it for "only --spec". The tile check compares with the booked value.
(b) Met for --spec with drafts, plain steps and --chat (MEASURED for the start, READ for the steps); not for the repeat check (P1-2). Unset, empty: ship. Only one set: that one counts, the other is ship. "staging": 0x2000df597ffa / 0x20005f5b5ffa. none, names and numbers win. A blank, a swapped set and a bit without a name are refused.
(c) Met, READ from the diff: p8, slots, flagpeer/flagbeside, draft settings, prompt untouched. The equal prompt dumps (15 of 15) and lists (24 of 24) are the lane's, not repeated.
(d) Not met, P1-1. Missing kernel file: refused, MEASURED with gu_deal taken away (--spec and --chat rc=2; with "staging" rc=0, correct). VJ_FLOW_KA_VRAM unset: refused.

## Old scripts
Searched: the lane scripts of the project and scripts up to three levels deep in the build folders. Three set the flow for --spec without naming the sets: cldraft/work/spec.sh, cldraft/work/spec3.sh, dspark/work/spec3.sh (24/25 Dec). They name their own old program and module folder; with a dec2 program they would get the new sets or a refusal. dec2b/dry/unset.sh does it on purpose. None found in main/work, none that sets only one of the two. The two scripts with PLANAR=1 (clmega) do not use --spec or --chat.

## Faults (MEASURED, faults.py: five tests, for main() also book.sh and a missing kernel)
My seven missed ones: 7 of 7 caught now. Eight new ones: 5 caught, 3 missed:
 - the start line shows the one-row set twice: missed.
 - the kernels of the default are not looked for in the first check: result unchanged, because the second check (SPEC ARMS) refuses. That one runs for dspark/both and chat, not for DRAFT=none.
 - verify() does not take the switches of the pass (iq_spec_decode.hpp:282): missed. The most important gap: the report would name the ship sets while the old ones run. The tests call step_switches() themselves, never verify().

## Hand-over table at 1,047,744 (MEASURED on recorded lists, own count, place = kind by kernel names and size)
| rows | staging | ship | + flagpeer | + flagbeside | both |
|---|---|---|---|---|---|
| 1 | 344 of 642 | 406 of 704 | 166 | 308 | 68 |
| 6 | 974 of 1,917 | 912 of 1,944 | 272 | 700 | 60 |
One row: 104 new, 42 gone, flagbeside closes 68: confirmed. Six rows: flagbeside closes 162: confirmed. My count gives 266 new and 328 gone; 76 of each I attribute to the same window rows read by a renamed kernel (csa_rows_p2h4/h5), which gives the lane's 190 and 252 (DERIVED). Left with both, one / six rows: 40 / 40 status words, 16 / 16 copies of card 0 read by cards 1 and 2, 12 / 4 marks of card 2.

## flagbeside and flagpeer: my view (both are my own code, so this is not an independent opinion)
Do not switch them on in this merge.
 - For: they close most open places, flagbeside most of the new long-context ones.
 - Against: no wrong value or freeze is known that comes from an open place. flagbeside was wrong once (layer 13, corrected after 0154f9f8). It adds 4 launches per step, DERIVED 10 to 40 us. The flagpeer kernels are shown equal only in simulation. Neither is in the ship sets or the combined run, and even both leave 68 / 60 places open.
 - Next: a whole-model comparison of its own, same words and time, at a short place and 1M; flagbeside first, flagpeer after it.

## Not covered
No card run: no logits, speed or real memory use. The faults ran against five tests, not all. VJ_SPEC_CAPTURE_* only looked at, not run. VJ_IQ_PLANAR_Q1=1 and VJ_IQ_EXPERT_ORDER=0 are accepted (dry rc=0); their effect on the ship sets was not followed.

VERDICT: FAIL

# Audit A: iq1m/merge-dec2 b380ba7b (on ed3ee580), 26 Dec
CPU only, no card run, nothing changed in the branch. Scripts and logs: clrace3/work/audit_dec3/ (build.sh, dry.py, book.sh, check.sh, faults.py). MEASURED = run by me on the CPU.
Build: MEASURED, 18 of 19 objects byte-equal to dec3b; quant_repacker.o has the same code and constants, only two local labels are numbered differently (its source is unchanged), so iq is not byte-equal either. Same 235 modules as dec2b. dec3b/commit is b380ba7b, diff empty.

## Findings
P0: none. P1: none.
P2:
 - test_spec_pass in the lane's check.log is rc=1. That was the version before the last change of the test (it asked for a one-row step in a pass whose row counts depend on the clock). On the final commit: MEASURED 84 of 84 runs pass, 60 of them 20 at a time.
 - Not caught by any test: repeat() without the line that sets the matrices (dense_form). Matters only for VJ_SPEC_DRAFT=both with VJ_IQ_DENSE_P8=3.
 - VJ_IQ_M6_ROUTED_MODE is refused with any value, also with the usual one written out. Too strict, harmless.
## Requirements
 - What is printed is what runs. Refused before the cards, MEASURED rc=2 for --spec and --chat: VJ_IQ_VERIFY_FLOW not 1, VJ_CODE_BOTH not 1, VJ_IQ_PLANAR=1, VJ_IQ_PLANAR_Q1=1, VJ_IQ_EXPERT_ORDER=0, VJ_FLOW_KA_VRAM unset, VJ_IQ_M6_ROUTED_MODE. READ: each variable of the new table against the place where the engine reads it: same comparison everywhere. Looked for further ways to lose a switch quietly (index chain, compact index, down/gate kernels): none found that a variable can cause.
 - Arms from 100 on: refused before the cards without named sets, and if what they add cannot run. MEASURED.
 - repeat(): takes the sets of a pass, per number of rows, gives the old ones back, names what it runs, leaves gudeal out without one expert order. READ and MEASURED (stand-ins).
 - Defaults otherwise unchanged: core/ differs from ed3ee580 only by the new header with the checks (READ), so launches are the same for the same switches; prompt launch lists 15 of 15 equal to staging (MEASURED); combined run dry equal to draft8 in 6 of 6. The 24 decode lists are the lane's, not repeated.
 - Tests on the final commit, MEASURED: all of check_dec3.sh repeated in my folder, see audit_dec3/check.log.
## Faults
My 15 old ones: 15 of 15 caught, the three missed ones included. Six new ones: 5 caught, 1 missed (above).
## Not covered
No card run: no logits, speed or memory.

VERDICT A: PASS

# Audit B: iq1m/clprefill-scoreboard 843078b5 + 9fa4a7b0 (on b380ba7b), 26 Dec
CPU only. Scripts: clrace3/work/audit_sb/ (faults.py). Build: MEASURED, iq_prefill_decode.o and iq byte-equal to draft9.

## Findings
P0: none. P1: none.
P2:
 - VJ_SPEC_PACED=0 has no effect on the reading, but the start still prints "SPEC PACED text ..." and refuses a missing name (MEASURED). score.sh uses that line as proof that the build paces; it always sets 1 itself, so its runs are right.
 - No test fails when the rests during the first reading are taken out (MEASURED). The code asks for a rest before every step (READ). This is the line that keeps 1,200 words away from the heat stop.
 - The first reading ends at word 1,072, which is no multiple of six, so the last 128 words fall into other groups of six than in an ordinary reading. The words are the same, the last bits need not be (INFERENCE; the stand-in cannot show it). Keeping 1,068 words would give the same groups. All passes of one load begin with the same bits, so the levels are not touched.
 - scoreboard.py names p8 from the number of matrices only if a card has none; a partly filled card would pass. context() calls m1m@ "really read"; score.sh uses p1m only.
## Requirements
 - Off by default and without effect: unset or empty = no place, old path (MEASURED test and dry run, READ).
 - Same state after a paced reading: the state is kept complete (windows, K/V, index keys, compressor rests) and put back like a state file; same words written as after an ordinary reading, MEASURED on stand-ins only. Bits: see P2.
 - Later passes read 128 words again: MEASURED, 22 steps instead of 51 with the 300-word test text.
 - Matrix line: counts the entries that decide the kernel choice (images().at), printed after loading; form 1 = stored that way and the only form (READ). Never seen on a card yet.
Faults: 7 planted, 5 caught, missed: the rests (above) and "no new target after the reading" (stand-in cannot tell).
## score.sh and scoreboard.py: do the four loads measure what the rows claim?
MEASURED with --cpu (all four rc=0) and READ:
| point | result |
|---|---|
| slots | old-new 36, stack 188 (64 full + 124 small). The table takes the number from the log |
| p8 | old-new none, stack stored at loading; named from the matrix line, refused if a card has none |
| switches | old-new: staging, arms 1xx = exactly ship-row1 / ship-rows (0x2000df597ffa + 0x742000000000000, 0x20005f5b5ffa + 0x4762081200000000). stack: default of the build |
| words | written freely: no given text anywhere; a given text would be marked SAME |
| context | short: read. 1m: a real tail on a built state, said in the table. The 12,288-word tail ends at the state; writing begins 192 and 384 real words behind it (READ) |
| first pass | counts in the plain rows. Staging plain has ONLY the first pass of each place, new default plain two later ones, stack plain one of each |
First pass: at 36 slots it was 1 to 2 % away from later plain passes in two old logs (long3_m12k, long4_m12k) with up to 17 % more fetches (MEASURED). With 188 slots the cache is filled by 192 words only, so the first plain pass will fetch more. The range column shows it. Do not read plain staging against plain new default as a gain. Advice: print the first pass apart.
Time: about 5 to 7 s per pass in old logs (DERIVED), so about 190 to 240 s for the longest loads: fits in 280 s (ESTIMATE). If one pass is dropped the reader refuses the whole log.
Reader: 13 planted faults refused, 7 of 7 lines as in HANDOFF.md (MEASURED).
## Not covered
No card run. That the three novels are what their names say was not checked, only 1,200 words each.

VERDICT B: PASS

# Audit C: iq1m/clctx-probe 44921f7f (on 9fa4a7b0), 26 Dec
CPU only. Scripts: clrace3/work/audit_pr/ (build.sh, faults.py, lists.sh). Build: MEASURED, iq_prefill_decode.o byte-equal to probeb; my iq differs from probeb/iq (other link order, not compared further).

## Findings
P0: none. P1: none.
P2:
 - Read-back. The steps get no launch, copy or wait more, but with the probe on EVERY replay ends with a read-back of the cards, and a pass or replay with a difference reads everything. That is copies on the cards (kfd_memcpy_u32, READ), between steps and outside the clock of timed passes, never inside a step. The words "no added launch, copy or wait in either case" hold for the steps, not for the whole run. DERIVED at 1,047,744 words: about 0.93 GB per card for each differing pass, in pieces of 1 MiB; not in the time planning (READ).
 - Host copy against card. The probe reads only buffers that the engine itself has already copied and uses, so never earlier than the engine (READ). But flagbeside is not in the default sets: picks and window rows come from card 0, the awaited flag from card 1. If such a copy were ever late, the probe would name "picks" or "window" though the cards were right. How to tell: only that quantity differs and router, last and word stay equal; for a window row all three cards then differ from the host. Such a line must not be read as a wrong result without this look.
 - The probe takes host time between launches (its line "cost"), so plain passes with it are no speed level, and a fault that hangs on timing can stay away. Silence is no proof that the fault is gone.
 - Faults missed by the lane's test: 1, 2, 3 and 5 below. My cases catch 1, 2 and 5; they go into merge-stack1. 3 stays without a test.
 - The lane's log shows no refusal of VJ_SPEC_PROBE=yes or of --chat: both lines there are the refusal of another switch (kavram). MEASURED by me with the full environment: both are refused for the right reason.
 - Engram rows of a timed pass are summed behind the pass from a ring of 4,096 places: a pass of more than 4,096 words would report a difference that is none. Runs here write 192; the tool takes at most 2,000 (READ).
## Requirements
| point | result |
|---|---|
| off: nothing changes | MEASURED: launch lists of the test program equal to dec3b in 8 of 8 (1,200 and 1,047,744 words, 1 and 6 rows, both sets); no line, no read-back in test_spec_pass. The step line is only moved into a function (READ) |
| on: same launches in the step | MEASURED: 8 of 8 lists identical with and without |
| core/ and ops/ unchanged | MEASURED, git diff empty |
| first difference named | MEASURED: lane test 80 of 80 planted rows, flow test passes |
| kept sums of another arm, text, switch set | other switches: told, not judged. Other text: never the reference. Both MEASURED. Order of experts and M25 form: READ |
| same words, no difference reported | MEASURED on stand-ins: free writing, a given text with a forced word, two texts of one length, timed pass against replay |
| probe stays on | switched off behind failed passes and replays, the hunt's own probe stays: MEASURED |
Lane tests repeated: spec_pass, chat_run, iq_prefill_flow_m6, spec_arms, spec_long, spec_hunt, iq_prefill_rollback: all rc=0.
## Own planted faults (lane test / with my cases)
1 compared with a pass of another text: missed / caught. 2 Engram row of the next place: missed / caught. 3 order of experts and M25 form not asked: missed / missed. 4 goes on behind a step that kept other rows: caught / caught. 5 word from the given text instead of the model's own: missed / caught.
## Not covered
No card run. The real order of host writes between cards cannot be shown on the CPU.

VERDICT C: PASS
