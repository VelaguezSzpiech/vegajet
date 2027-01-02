# Qwen4 swarm: 20 to 30 chats, 120K context, goal 100 tok/s each (owner, 2026-12-25)
Bench: vj_q4_swarm.cpp here, binaries /srv/dev-bulk/builds/qwen4-swarm. Live server unchanged. src128 = test copy of ccb80696 with block selection up to 131072 tokens (CPU tests exact, strict gate passed).
## 1. MEASURED 2026-12-25, live kernels, TP=3, 30 prompts of 4K to 14.6K tokens: log/sweep.log
Drafts off, without heat pauses: 4 chats 108 each, 6: 87, 8: 73, 10: 59, 16: 46, 20: 38, 30: 28 (835 in all, step 36 ms).
60 s, 30 chats: 394 tok/s in all on the clock, 53 % of the time heat pauses with the blower at 100 %.
## 2. MEMORY (derived)
KV is fp16, both KV heads on every card. Card 0 has 9.61 GiB because it gets 192 of 512 (37.5 %) of every split weight.
## Waiting: log/prof.log (kernel profile, 1/8/20/30 chats), log/audit.log (4K to 121K context)
## 3. HEAT, from the guard's one-second log, 60 s runs with 20 and 30 chats (MEASURED)
Running about 192 to 204 W median at 1648 to 1696 MHz, paused about 30 W, mean 105 to 117 W per card. Blower 2463 RPM the whole time.
gpuq accepts only a 200 W cap (broker.py telemetry()), any other value locks the cards. A power-cap sweep needs the owner's yes to change that check.
DERIVED from section 3: average power each card can hold just below the pause limits, blower at 100 %: 0c about 135 W, 45 about 138 W, 48 only about 111 W (assumed inlet 30 C). A 155 W cap would still pause on 48.
QUEUED: qwen4-clock-sweep, 6 x 60 s, 30 chats, core clock 1725/1606/1485/1386/1282/1725 MHz, memory 1140 MHz, cap 200 W (clockstep.sh, log/clk.log). Profile now prints all three cards.
OWNER 2026-12-25: heat first, then K8V4 KV with 1/0/1 heads, big weight share on card 45, paged KV pool, 30 chats, 128K, 32 rows, adaptive drafts, larger prefix cache in host memory. No MFlashKV. Target step 14 to 18 ms. No engine code before profile and audit report. KV change needs a quality check against fp16.
## 4. KERNEL PROFILE, all three cards (MEASURED, 2.5K context, log/prof.log)
Step without profiler: 1 chat 5.35 ms, 8: 13.07, 20: 25.09, 30: 34.14. Profiled, 30 chats, card 0 in ms:
full attention scores + values 6.2, linear attention (set16, stage_gate, out16) 6.9, experts and router 8.2, hyper-connections 4.4, head 1.6.
Exchange kernel ar_hc_ahead (includes waiting): card 0 3.9, card 1 (45) 7.4, card 2 (48) 6.6. So card 0, with the 37.5 % share, is ALREADY the straggler by about 3 ms.
DERIVED: moving that share to card 45 moves the straggler, it does not add one, apart from the x8 link. 8/0/8 attention heads give cards 0 and 48 a third more of the scores and values work than card 0 has now: about +2.1 ms unless those kernels get faster.
## 5. POWER CAP
Owner, 2026-12-25: agents may adjust the max wattage. Monitor change to 100..200 W staged (gpuq-coordinator switch_both.sh); before it is live any other cap locks the cards. Then qwen4-cap-sweep, capstep.sh, log/cap.log.
## PAUSED 2026-12-25 14:12, RESUMED minutes later by the owner directly in this session: continue, in parallel with the other sessions
The DeepSeek session reports a user order: one model optimization session at a time. Clock sweep, cap sweep and monitor update withdrawn before they ran; clocks and cap never changed. The audit run finishes (log/audit.log).
Resume on the user's word: 1. read audit.log  2. clock sweep (clockstep.sh, vj_q4_clk)  3. root: /usr/local/libexec/gpuq/next/switch_both.sh  4. cap sweep (capstep.sh, vj_q4_cap).
## 6. CLOCK SWEEP (MEASURED 2026-12-25 14:19 to 14:26, 30 chats, 2.5K prompts, 60 s each, one load, memory 1140 MHz, cap 200 W, log/clk.log)
On the clock / without pauses / paused: 1725 cold start 501/829/23.7 s, 1606 475/824/25.6, 1485 523/780/19.8, 1386 582/742/12.9, 1282 627/696/6.0, 1725 again 409/851/31.2. 149,760 tokens equal.
Average power per card stays near 106 to 116 W whatever the clock: that is the cooling limit. Below 1600 MHz only the HBM of card 48 (69 C) causes pauses.
Not tested: 1143 MHz.
## 7. CONTEXT (MEASURED 2026-12-25, one chat, 128K test build, log/audit.log)
Without pauses: 4K 174 to 180 tok/s, 16K 165, 65K 153, 121K 136. Not flat: +1.7 ms per step, of it qsa_select 347 -> 1,844 us, qsa_blocks 115 -> 255. Reading 122K cold: 287 s, 821 tok/s without pauses.
Power cap sweep and monitor update dropped: the clock sweep answered the question, and the update holds up other sessions.
## 8. ATTENTION, branch qwen4/swarm-attn e0e5be81 (ESTIMATE, simulator 3d90b9a1ce3b, all bit-equal)
Heads of one K/V head share its reads. 30 rows, us per layer: card 0 scores+values 523 -> 292, card 45 442 -> 308. VJ_Q4_SHARED_ATTN=8 (from 8 rows). qsa_select 147 -> 31 at 121K, VJ_Q4_WIDE_SELECT=1.
Index scan for 30 chats x 121K: 440 us per layer, 4.4 ms per step (ESTIMATE); reading alone is 276 us. Next target for long contexts.
RUNNING: card run qwen4-shared-attention, log/attn1.log. Lanes: swarm-gdn (dense int8 kernels, 6.4 ms), swarm-hc (hyper-connections, 4.4 ms).
## 9. SHARED ATTENTION on the cards (MEASURED 2026-12-25, old and new alternating in one load, 2.5K prompts, log/attn1.log)
30 chats: median step 35.59, 34.79 old -> 31.74, 31.67 ms new; 845, 864 -> 946, 950 tok/s without pauses. 40-step mean 34.25 -> 31.26 ms. 16 chats: 21.20, 21.14 -> 19.82, 19.80 ms; 754, 758 -> 803, 807. 21,458 tokens equal.
Card 0 per step: scores+values 6.20 -> 2.97 ms with weights, select 0.34 -> 0.15. Card 45 values 3.03 -> 1.76 (two K/V heads). Forecast 2.3 ms on card 0 for scores+values, measured 3.2: the simulator was too careful here.
GOOD, keep. Base for the next card runs: qwen4/swarm-attn e0e5be81 with both switches.
## 10. DENSE INT8 AND HYPER-CONNECTIONS (ESTIMATE, simulator, workers stopped 14:51, now on qwen4/swarm-attn)
Set product 580 groups, 30 rows: 79 -> 49 us with 8 waves (9: 55, 10: 57). Output product: 34.5 -> 27.5 with 9 waves. Switch VJ_Q4_DENSE_ROWS=1.
Hyper-connection pair, 30 rows: 55 -> 36 us, 81 places per step, about 1.5 ms. Switch VJ_Q4_HC_ROWS=1.
TRAP: the simulator undercounts kernels whose waves end before a barrier (showed 9.4 + 8.9 us, true about 18.5 + 17.4). Forecast such kernels with a build without the early return.
## 11. EXCHANGE (found 2026-12-25)
Card 45 sits in a slot with x8 wiring (40:01.3, 8 GT/s, max x8); the others have x16. 30 rows: 184 KB per peer, 368 KB out of each card per exchange; at about 6.5 GB/s 57 us (ESTIMATE), measured 55 us on card 0, 72 to 75 on the others (waiting included). 80 exchanges per step.
Of every 8-byte cell 2 bytes are a tag and one value slot in nine is empty. New vj_q4_ar_packed: 4 values per cell, one 64-bit checksum per wave: 24 -> 16.25 bytes per lane. Same values, same order of the sum. Emulator (9, 30 rows) and simulator EXACT, spoiled cell refused. ESTIMATE about 18 us per exchange, 1.4 ms per step at 30 chats. Switch VJ_Q4_AR_PACKED=1.
## 12. DENSE ROWS + HC ROWS on the cards (MEASURED 2026-12-25, alternating in one load, 2.5K prompts, log/rows1.log)
30 chats: 32.61, 31.82 -> 29.95, 29.82 ms median; 923, 944 -> 1,003, 1,007 tok/s without pauses. 16 chats: 19.94, 19.94 -> 18.82, 18.78 ms; 797, 804 -> 851, 854. 24,762 tokens equal.
Dense rows alone, 30 chats: 30.73 ms (once), so hc rows bring about 0.8 ms and dense rows about 1.5. Card 0, us: set 3,113 -> 1,967, out 1,584 -> 1,294, hc pair 4,405 -> 3,589 (forecast 2.9 ms: a fifth slower than the simulator said).
GOOD, keep both. Host part of a step at 30 chats: inputs 0.71 ms, recording 0.78 ms.
## 13. READY, NOT MEASURED (on the branch, vj_q4_swarm3 + k3)
VJ_Q4_HEAD16=1: output head reads its weights once per 16 tokens instead of 8 (gate PASS, simulation running). VJ_Q4_HOST_THREADS=3: inputs and uploads on 4 threads; a round costs 2 us, thread checker clean. Target: the 1.5 ms host part at 30 chats.
Left alone: GDN state update, 71 us per layer against 56 us for reading and writing the state (47 MB).
## 14. PACKED EXCHANGE on the cards (MEASURED 2026-12-25, alternating in one load, log/arp1.log)
30 chats: 29.83 (the first run, 30.65, was still warming up) -> 28.86, 28.83 ms; 1,007 -> 1,038, 1,043 tok/s without pauses. 16 chats: 18.85, 18.85 -> 18.37, 18.31 ms; 844, 848 -> 869, 877. 24,778 tokens equal.
Card 0 per step: 4,685 -> 3,226 us for the exchange (forecast 1.4 ms, measured 1.46 in the profile, 1.0 in the whole step). GOOD, keep.
CORRECTION to 13: the first head simulation did not fail because of a rebuilt file. The kernel used s_set_gpr_idx_on (indexed registers in a rolled loop), which the simulator does not know. Unrolled with fixed offsets: 44 registers, gate PASS.
## 15. HEAD 16 + HOST THREADS on the cards (MEASURED 2026-12-25, one load, log/head1.log)
30 chats, median ms: neither 28.85, 28.68; head only 28.24; threads only 28.28; both 28.03, 27.72. 1,040, 1,047 -> 1,072, 1,084 tok/s without pauses. 16 chats: 18.30, 18.27 -> 17.87, 17.88 ms; 875, 878 -> 896, 898. 28,566 tokens equal.
Head 1,630 -> 1,105 us (forecast 1,043). Host part still 1.23 ms: inputs 0.47, upload and recording 0.76. GOOD, keep both.
## 16. REAL SPEED WITH HEAT PAUSES, all new kernels (MEASURED 2026-12-25, 60 s each, 2.5K prompts, one run each, log/clk2.log)
30 chats, tok/s on the clock / without pauses / pause seconds: 1725 MHz 558 / 1,022 / 27.5; 1386 747 / 915 / 11.0; 1282 796 / 867 / 4.9. Old kernels at 1282: 627 / 696 / 6.0.
16 chats: 1725 475 / 881 / 27.7; 1282 708 / 708 / 0.0 (22.3 ms, 44.3 per chat). 132,720 tokens equal.
At 1386 and below only the memory of card 48 (69 to 70 C) causes the pauses. Clock, cap and memory clock read back: high, 1725 / 1140 MHz, 200 W.
TRAP: `setsid cmd &` gives the wrong pid to wait for; the read-back right after the job showed "manual" although the helper restored the clock a moment later. Wait for its "restored" lines.
Switches: VJ_Q4_SHARED_ATTN=8 VJ_Q4_WIDE_SELECT=1 VJ_Q4_DENSE_ROWS=1 VJ_Q4_HC_ROWS=1 VJ_Q4_AR_PACKED=1 VJ_Q4_HEAD16=1 VJ_Q4_HOST_THREADS=3. Branch qwen4/swarm-attn 858160bf, binary vj_q4_swarm3, kernels k3. Live install unchanged.
OWNER 2026-12-25 evening: build as if heat were not an issue. Design and judge at 1725 MHz by speed without pauses; no work on lower clocks. The heat guard and its limits stay as they are. Target: 20 to 30 open agents, as many as possible of the active ones at 100 tok/s each.
## 17. DRAFTS with the new kernels (MEASURED 2026-12-25 19:45, 1725 MHz, 2.5K prompts, 6 s each, tok/s without pauses, log/draft1.log)
8 chats, 3 drafts, alternating: old 78.7, 78.2 per chat -> new 92.9, 95.6 (+20 %). New, per chat (slowest): 4 chats 140 (123); 6: 120 (103); 8: 94 (80), with 2 drafts 95 (86); 10: 87 (68), 2 drafts 84 (74); 12: 75 (59), 1 draft 72 (68).
No drafts: 8 chats 77 (13.0 ms), 12: 64 (15.6 ms). So 100 each on average holds up to about 7 chats (6 measured, 8 just below). Drafts pay at every size tested up to 12. 29,204 tokens equal.
## 18. COMPRESSED CACHE QUALITY (MEASURED 2026-12-25, 36,860 positions, texts of 4K to 16K tokens, rounded inside the fp16 cache, log/quality1.log)
Real next token predicted: fp16 85.784 %, K8V8 85.819 %, K8V4 85.733 % (19 positions fewer, noise). Same prediction as fp16: 98.01 % / 97.68 %. Positions where fp16 leads by more than 2: changed 1 / 5 of 28,827.
VERDICT: K8V4 with 8-bit index keys passes at up to 16K. Texts were mostly code. NOT tested: 64K to 120K, free generation, tool calls. Repeat at 120K before it goes live.
## 19. REAL COMPRESSED CACHE (MEASURED 2026-12-25 20:18, commit b9976603, k5, logs pq0/pq1/ps0/ps1). Separate loads, so compare only "without pauses".
Quality, 36,860 positions: right next token 85.749 % (fp16 85.784 %, 13 fewer), same as fp16 97.66 %, clear ones changed 4 of 28,827.
Speed fp16 -> packed, ms: 30 chats 27.92, 27.55 -> 28.06, 27.09 (profile step 27.24 -> 26.64); 16 chats 17.81 -> 17.47. Per chat with 3 drafts: 8 chats 96.7, 98.1 -> 94.7, 96.8; 4 chats 143.6 -> 137.0; 1 chat 305 -> 315 (texts differ, so rows differ). Prefill 910 -> 1,032 tok/s (+13 %).
Card 0 kernels at 30: scores 1,482 -> 840 us, values 1,438 -> 1,314, index scan 201 -> 130.
Memory: buffers 20.33 -> 16.48 GiB with 30 x 8K. GOOD, keep. Open: 120K quality, K/V heads 1/0/1.
## 20. COMPRESSED CACHE AT 120K (MEASURED 2026-12-25, one text, 122,879 positions, logs pl0/pl1)
Right next token 88.920 % (fp16 88.919 %), same as fp16 98.05 %, clear ones changed 15 of 100,629. Prefill 802 -> 941 tok/s. PASS. Still open: free generation and tool calls.
## 21. CACHE SPLIT 8/0/8 (MEASURED 2026-12-25 20:40, commit 59bb3cf0, k6, logs sq/ss/sf)
Quality 85.700 % (fp16 85.784 %), clear ones changed 1 of 28,827. 30 x 120K reserved: FITS, 4.01 GiB free on cards 0 and 2, 19.08 on card 1.
Step without pauses, packed 6/5/5 -> split: 30 chats 27.09 -> 28.15 ms, 16 chats 17.47 -> 18.29; 8 chats with drafts 95.8 -> 94.2 per chat; prefill 1,032 -> 989 tok/s.
OPEN BUG: 1 run differs (prompt 0, token 584; 1 chat with drafts against an earlier batch run). Not promoted until explained.
Pin check, first try 20:45: NO RESULT. The model was still loading when the 180 s limit ended the job (normal load 57 s; other sessions read from the same drive). Limits raised.
Pin check, second try 20:59: FAILED, my program hung. DIRECT and PINNED (7,040 tokens, 1,011 tok/s) finished, cards idle from about second 80 until the 420 s limit. All queue waits abort after 10 s; the only wait without a limit is PrefixCache::run (suspect, not proven). vj_q4_swarm8: limit there, 60 s watchdog with a backtrace.
Bits by rows per step, split cache (sh_split.log): 3,200 positions, rows 32 9 16 1 and checks of 2 4 6 8: 0 scores differ. The token of section 21 is still unexplained (that run had 1 chat after batches, snapshots and real drafts).
Pin check, third try 21:16: CAUSE FOUND. PrefixCache::run while saving the 7,040-token start: 2 of 260 async copies still open after 10 s (135.5 MB in all, largest 1.83 MB). Why they stay open is not known. vj_q4_swarm9: large starts copy in pieces of 1 MB, one per card at a time; normal snapshots (133 KB copies) unchanged, now with the 10 s limit.
Bits by rows per step, compressed cache without the split: also 0 scores differ.
Bits by rows per step, full cache: see sh_full.log. Next: odd.sh, every kind of run against 1,000 plainly computed tokens of 3 chats (split and compressed).
Pin check, fourth try 21:20, and odd.sh: NOT STARTED, "gpuq: closed: stale or invalid heartbeat". Seconds later mode managed, no latch, nothing to recover. Resubmitted.
Pin check, fifth try 21:25: FAILED while restoring. With one copy per card at a time 1 of 3 still never ended (pieces of 0.75 and 1 MB). Number of copies REFUTED as the cause; cause unknown. vj_q4_swarm11: pinned starts use the blocking copy (sys->copy), 60 s watchdog around it.
## 22. THE ODD TOKEN (MEASURED 2026-12-25 21:30, odd.sh)
Split: 1 run of 14,010 tokens differs (4 chats, 3 drafts, prompt 2, token 69). Compressed without split: 0 of 14,105. With section 21: 2 odd runs in about 24,000 tokens, both split, both with drafts. Too few to call the split the cause. Ruled out: rows per step, buffer sizes, exchange banks (by reading). Next: often.sh, 10 draft runs per cache, full cache too.
Pin check 21:35 rc 0 but almost worthless: --pincheck had become a token count, the script passed 1. Repeated as pin2.sh with 200. The copies themselves no longer hang (blocking copy).
## 23. REAL 118K CONTEXTS (MEASURED 2026-12-25 21:42, split cache, vj_q4_swarm11, log/r120.log). PROVISIONAL: odd token open, copied start not yet checked against self-read chats
30 chats x 118,081 tokens really in card memory: 4.87 GiB free on cards 0 and 2, 20.01 on card 1. One shared start of 118,016 tokens, read once (946 tok/s without pauses, 237 s with them), copied into 30 chats; all 30 ready in 2.1 s.
No pauses, per chat (slowest): 30: 31.6 / 32.4, step 31.63 / 30.85 ms; 16: 49.5, 20.01 ms; with 3 drafts 8: 85.3 (76.6); 6: 102.4 (89.2); 4: 129.6 (110.1).
With heat pauses: 30: 15.3 / 14.6; 16: 28.8; 8: 38.5; 6: 54.4; 4: 85.8.
Profile at 30 chats: blocks_packed (index scan) 2.76 ms on cards 0 and 2, about 0 with short contexts: the cost of long context. Exchange 4.8 ms, 11.1 on card 1 (it waits there).
Odd token again: 4 chats, 3 drafts, prompt 1, token 150; 8,417 tokens compared. Third case, all split, all with drafts.
## 24. COPIED START, REPEATED (MEASURED 2026-12-25 21:46, pin2.sh, split cache)
PASS for the copy: 3 chats with a copied start of 7,040 tokens wrote the same 200 tokens as chats that read everything themselves. The run as a whole failed on the odd token: prompt 2, token 39.
CORRECTION: "differs" is printed before the RESULT line of its own run. This one belongs to 30 chats WITHOUT drafts, so drafts are REFUTED as the cause. Four cases now (1, 4, 4 and 30 chats), all split.
Next: twins.sh, 30 equal chats, score bits compared in every row of every step, states compared at the first difference (card and layer).
## 25. THE ODD TOKEN IS NOT THE SPLIT (MEASURED 2026-12-25 22:14, often.sh, 10 runs of 4 chats with 3 drafts per cache)
Odd runs: split 5 (24,319 tokens), compressed 24 (26,959; many repeat the same place, 0@332 and 3@78, so those references themselves may be odd), FULL CACHE 4 (25,441). The split and the compressed cache are REFUTED as the cause.
Time line: 0 odd runs in 504,537 tokens until 20:18, 37 in about 129,000 since 20:38. In between: split code (swarm6, k6), and whatever changed on the machine.
twins.sh (30 equal chats, score bits): split 0 of 53,880 rows, compressed 0 of 50,400. It cannot see a wrong input that is the same for all rows.
Clean: all users of the changed structs are in vj_q4_full_attn.co (rebuilt); model file and n-gram table equal in memory and on the drive (46.5 GB); RAS counters of all cards 0.
Next: when.sh, program of 20:18 against the current one under the same conditions.
twins.sh, full cache (22:14): 0 of 48,090 rows odd. All three caches together: 0 of 152,370 rows, about 5,080 steps of 30 rows.
## 26. NOT MY UPDATE EITHER (MEASURED 2026-12-25 22:33, when.sh, full cache, 10 runs of 4 chats with 3 drafts)
Program of 20:18 (swarm5, k5): 21 of its runs differ (24,053 tokens). Current (swarm11, k6): 18 (23,574). The same old program had 0 odd runs until 20:18: code REFUTED, machine or conditions remain. The first run of a load differs most often from the later ones. No clock, cap, link or driver change found between 20:05 and 20:45.
Next: pairs.sh, 15 texts in two chats each, given tokens, rows 30x1, 4x3, 8x3 with rollbacks; input bits and score bits checked apart; new switches on, then off (as the live server computes).
## 27. CARDS AND INPUTS ARE CLEAN WITH GIVEN TOKENS (MEASURED 2026-12-25 22:44, pairs.sh, full cache)
Switches on: 69,414 rows, off: 48,666 rows; 30x1, 4x3, 8x3 with rollbacks: 0 odd, inputs and scores. So neither RAM nor a card gives random wrong results there.
CORRECTION to 25/26: "0 odd in 504,537 tokens" was mostly plain decoding. Runs with drafts before 20:18: 30, none odd; since then 10 of 4:3 give 4 to 21. The machine is therefore NOT shown to be the cause. Not covered by pairs: uneven rows per chat (they depend on timing), real drafts.
Next: auditrun.sh, the failing plan itself with every score checked against the first time the same text was computed.
## 28. CAUSE OF THE ODD TOKENS: MY PACKED EXCHANGE (MEASURED 2026-12-25 22:48, auditrun.sh)
27,460 rows, 17,094 met before. Three original odd steps (places 2500, 2535, 2512), input bits equal every time, ALL with exactly 8 rows right after a step of 11, 9 and 14 rows. The other reports are the same chat afterwards.
Code: ar_packed (more than 8 rows, 1b24f71a/f65f5f14, 15:05 today) writes untagged fp16 values into the cells of the tagged exchange (8 rows or less). A left-over value whose bits equal the awaited tag passes as fresh; about 1.6e-5 per cell (calculated).
pairs/twins/shapes missed it: they never went from more than 8 rows to 8 or less with many tags, or restarted too seldom. The live server has no packed exchange. Machine REFUTED, sections 25 and 26 conclusions withdrawn.
Fix (vj_q4_swarm15): second half of ar_cells for ar_packed only. Test: fixed.sh, 16 runs, then VJ_Q4_AR_SHARED_CELLS=1 as control.
## 29. FIX PROVEN (MEASURED 2026-12-25 23:00, fixed.sh, vj_q4_swarm15)
Own cells for ar_packed: 16 runs each with the full and the split cache, every score compared: 0 odd of 36,313 + 35,712 rows met before. Shared cells again in the same load: 803 and 104 odd rows, first ones in steps of 5 to 8 rows after more than 8.
Speed, same load, 4 chats with 3 drafts, full cache: 144.0 per chat with the fix (12 runs), 143.1 shared (5 runs): no cost seen.
All exactness findings of sections 21 to 26 are explained by this; speeds there stay valid only as provisional. Next: real120.sh again.
## 30. FINAL SPEEDS AT 118K CONTEXT (MEASURED 2026-12-25 23:12, split cache, exchange fixed, vj_q4_swarm15, commit b7fe9f59, log/r120b.log)
Exact: 8,371 tokens, 0 runs differ. Copied start against self-read chats: 3 x 200 tokens and 1,778 in all, 0 differ.
No pauses, per chat (slowest): 30: 31.5 / 31.9, step 31.88 / 31.23 ms; 16: 48.8, 20.70 ms; 3 drafts 8: 84.5 (77.2); 6: 101.3 (87.7); 4: 129.5 (111.8).
With heat pauses: 30: 14.2 / 14.8; 16: 30.6; 8: 36.8; 6: 52.9; 4: 93.6. Memory free 4.87 / 20.00 / 4.87 GiB.
RANK: exchange 4.9 ms (card 1 11.1, it waits about 6 ms, mostly at full-attention sites, so moving expert weights to it does not help).
Index scan 2.75 ms on cards 0 AND 2, both compute the same scores; memory floor 1.39 ms (30 x 29,520 blocks x 132 B x 10 layers at 842 GB/s).
Idea: card 1 keeps the index keys (about 1.2 GB for 30 x 120K, 20 GiB free), scans and selects while cards 0 and 2 compute Q, K, V, then sends only the chosen block numbers. ESTIMATE up to about 2 ms of 31. Simulate before building.
## 31. TRACE BY LAYER AND EXPORT (MEASURED 2026-12-25 23:48, vj_q4_swarm16, mri.sh, split cache, fixed exchange, logs mri_short, mri_long)
Launches carry layer and stage labels (only with the profiler). mri/export.py builds mri/qwen4-swarm.html, csv tables and the zip from log/. Numbers: mri/trace_parts.csv, steps.csv.
Bench: an odd run no longer becomes the reference in check(); plan entries "N:Ktrace" and "0:0@Pread".

## 32. Index scan shared by the three cards (26 December, MEASURED, one load, 118K, log/scan1.log)
Old -> new, without heat pauses, tok/s per chat: 30 chats 31.7 -> 34.5 (step 31.61 -> 29.02 ms), 16: 49.8 -> 52.6 (19.95 -> 19.04), 8 with 3 drafts: 85.0 -> 89.8, 4 with 3 drafts: 129.2 -> 133.6.
With heat pauses: 30: 15.2 -> 15.1, 16: 27.4 -> 30.1, 8: 41.7 -> 44.9, 4: 84.0 -> 90.2. EXACT: 19,479 tokens, 0 runs differ. DERIVED before: -2 ms.
Share of card 1: 34 % 29.18, 47 % 29.02, 60 % 29.44 ms: flat, 47 % stays. Card 1 keeps 18.8 GiB free.
Next idea: card 1 takes the K/V head of card 0 for one third of the chats and that of card 2 for another third. The sum keeps its bits (0 + a + b). DERIVED -0.7 ms, and a third less cache on cards 0 and 2.
- 26 Dec 22:31: full export (log full1, page + zip in swarm/mri) and backup: swarm/backup.sh -> $HOME/Archive/qwen4-swarm (tested: source bundle clones, log equal)
- 26 Dec 22:45: abliterated weights at 118K (ablit1): same speeds, saved chats exact 4 of 4, 29,984 tokens, 0 differ. Original weights deleted. Work ended by the owner, see ../HANDOFF.md

## 33. SPRINT OF 26/27 DECEMBER, FINAL TABLE (MEASURED 01:38 to 01:47, 118K, logs cert1 and cert2, without heat pauses)
| Chats x words a step (drafts + 1) | old | exact (default) | turbo | slowest chat, exact / turbo | step ms, exact / turbo |
|---|---|---|---|---|---|
| 30x1 | 48.0 | 51.7 | 54.9 | 51.7 / 54.9 | 19.41 / 18.35 |
| 30x1, 60 s | not run (46.3 with the original weights) | 48.1 | 51.4 | 48.1 / 51.4 | 19.99 / 18.77 |
| 16x1 | 71.8 | 73.6 | 77.4 | 73.6 / 77.4 | 13.67 / 13.02 |
| 30x2 | 43.4 | 52.6 | 55.8 | 46.6 / 52.4 | 34.2 / 32.7 |
| 20x2 | 64.0 | 70.2 | 74.4 | 68.0 / 73.2 | 21.8 / 20.6 |
| 16x2 | 77.0 | 82.1 | 86.9 | 77.1 / 81.5 | 20.2 / 19.2 |
| 8x2 | 105.7 | 107.5 | 111.9 | 97.8 / 104.3 | 15.4 / 14.9 |
| 8x2 with copied drafts (Suffix) | 109.0 | 111.8 | not run | 101.7 | 15.6 |
| 8x4 | 113.1 | 112.8 | 113.0 | 93.7 / 97.3 | 16.7 / 14.8 |
| 4x4 | 157.7 | 160.4 | 143.8 and 160.5 | 145.9 / 145.7 | 15.3 / 14.5 |
| 1x1 | 161.0 | 163.5 | 171.3 | | 6.09 / 5.82 |
| 1x4 | 306.2 | 301.7 | not run | | 9.98 |
Exact: 106,992 tokens compared, 0 differ (cert1); saved chats 4 of 4 with 0 bytes different; with drafts the same text as without in 30 of 30 tasks.
Turbo = `VJ_Q4_GDN_HALF=1` (linear state in 16 bits) + `VJ_Q4_ATTN_BUDGET=512` (sparse attention reads 512 of 2,048 tokens). It writes other words. Strict check, exact -> turbo: next token on fresh text 66.01 -> 66.23 %, on text from the context 93.96 -> 94.08 %, facts 30 -> 30 of 30, code lines 24 -> 27, free programs that pass their tests 21 -> 22 of 24, calculations 6 -> 6 of 6; with drafts and rollbacks 21 -> 22 and 6 -> 6. Small samples: no damage seen, not a proof of equality.
Layers without experts, few experts, K/V head split, deeper drafts, SCAN_AHEAD, SCAN_MID, DRAFT_COST: lanes/DEAD_ENDS.md. Memory errors after the runs: ue 0, de 0 on all cards. Heat guard and clocks unchanged.
