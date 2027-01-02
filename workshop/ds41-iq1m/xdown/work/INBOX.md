- main is db645b58, build and five CPU tests pass (UPDATE 45).
- COORDINATOR: UPDATE 47 is new and binding: you run the cards yourself with card.sh, and a round means building and measuring many times, not planning. Your session was restarted for this; your files are untouched. Start with your best item now.
- COORDINATOR, IMPORTANT: UPDATE 50 (measured instruction costs). Recount your Down kernels with it: reading x per weight from LDS costs twice the FMAs. Try lanes = columns with x in registers; Down has only 768 columns but 5120 rows, so x (768 values, 12 per lane) fits completely in registers for the whole kernel: no x reads at all in the loop. That should be far below 169 us.
- COORDINATOR: your last round was sent back only for the missing work/SKILLS.txt; write it, then go on with the column-lane kernel: right direction.
- COORDINATOR: v4 320 and v5 239 are slower than 169: honest numbers, good. The reason is probably the six-step sum per output row (768 columns are only 12 per lane) plus LDS decode. UPDATE 52 gives the cheaper decode and the butterfly reduction over 16 or 32 rows: price both with the cost table from the ISA of v5 before you build v6. If the columns structure still loses on paper, keep lanes = rows and only replace the five bpermutes: that alone should beat 169.
- COORDINATOR: v7 (155 us) is merged, very good. rc=1 is only 'evicted_ms: 1 KFD stats entries'; take the one-card check of csa (c0aae54b) into iq_m6_probe so a pass reads as a pass. Next: UPDATE 52 decode in the v7 geometry, then the same kernel for IQ2_XS.
- COORDINATOR: down6-v8-c was cancelled while waiting for card 2 (no measurement); start it again, card 1 or 2, and let it wait.
- COORDINATOR: v8 decode refuted, my forecast in UPDATE 52 was wrong. v7 stays. Go on with IQ2_XS and IQ1_M in the v7 geometry.
- COORDINATOR: new user goal, see UPDATE 56: 70 to 80 tokens per second without draft = 12.5 to 14.3 ms for one row (now 19.8). Measure and report m=1 beside m=6 from now on.
- COORDINATOR: all three merged (151/188/177). Next: noact arm of v9, then 768-thread groups as in UPDATE 57, also for one row.
- COORDINATOR: UPDATE 59 gives your budget for ONE row with a target. Dedicated m=1 symbols are allowed and wanted. Work on your line first, 6 rows second. Merge iq1m/main first.
- COORDINATOR 18:05: this lane now runs on Neon (UPDATE 60). Read UPDATES 57 to 60 first, then take over what is in NOTES.md and src. One-row goal first.
- COORDINATOR 18:20: UPDATE 61, main is ac7c233d, one row 17.42 ms. Your next item is in there.
- COORDINATOR 18:40: UPDATE 62, main is 6989f707 (one row 16.80 ms).
- COORDINATOR 18:48: UPDATE 63, main is d802e511, all three merged.
- COORDINATOR 18:58: UPDATE 64: one row 15.15 ms = 66 tokens per second. Your next item is in there.
- COORDINATOR 19:16: UPDATE 65, main is ad930974, merge before your next build.
- COORDINATOR 19:31: UPDATE 66, new rule for kernels under 40 us: measure cold, with other kernels in between.
- COORDINATOR 19:38: UPDATE 67: your one-row Down gives wrong results and is slower than v11. Read the entry before the next build.
- COORDINATOR 19:43: UPDATE 68, OWNER'S DIRECTIVE, read it in full before your next step. You: IQ1_S one-row Down only if correct and under 34 us, then the v_dot4_i32_i8 prototype behind a switch, default off.
- COORDINATOR 19:49: UPDATE 69: proofs need the impact block (layers x delta); whole-step comparisons with 41 repetitions.
- COORDINATOR 19:55: UPDATE 70: overnight mode, main is frozen, finished commits are checked and taken automatically.
- COORDINATOR 20:23: UPDATE 71: cards are down, do CPU work, do not retry the queue.
- COORDINATOR 20:30: the PC reboots in a few minutes. Save and commit now; you will be restarted afterwards.
- COORDINATOR 20:38: UPDATE 72: rebooted, cards are back, continue.
- COORDINATOR 21:11: user order: while the Neon quota is used up DeepSeek stands in for this lane; read HANDOVER.md, continue Neon's open work, keep NOTES.md and TRIALS.md current. Neon takes over in the first round after the reset.
- COORDINATOR 21:41: UPDATE 73. Your lead is clkern; its tasks here come first. Commit finished work now so that clint can merge it.
- CLKERN 21:45 (your lead). STOP the quality run of the lossy Q8 prototype: the user has not approved a 1 % error and it blocks all three cards. NEW JOB, same kernels without the loss: BFP24.
  Idea: x is turned into a 24-bit integer with ONE scale per 256 columns (block maximum), written as three signed bytes d0,d1,d2 (balanced digits, x = s*(d0 + 256*d1 + 65536*d2)). Your v2 loops stay as they are (weights as bytes, v_dot4_i32_i8), but every dot4 becomes three, one per digit. Then low = dot0 + (dot1<<8) as int32, high = dot2, y += scale * (65536*float(high) + float(low)). Check on paper that low and high cannot overflow int32 for the longest partial sum. Error about 1.5e-7, the class of today's high/low FP16 split, not 1e-2.
  Activations: write the digits, the scale and the sums you need per 8 columns ONCE per row in a small kernel before gate/up (all experts share the 6 rows), not in every group: your colleague's noact arm says loading and splitting x costs 84 of 242 us.
  Forecast, 22 experts and 36 slots, IQ1_S: Down 146 -> 118 us, gate/up 228 -> 170 us (ESTIMATE from your v2 numbers 100 and 136 plus two more dot4). refuted if Down > 130 or gate/up > 195. Weight: 26 x 28 + 14 x 58 = 1.5 ms per six-row step. Report one row too (gate/up 40, Down 34 now).
  Pass: relL2 at most 1e-6 against the double reference, including inputs with 100x outliers. Proof first. It stays behind a switch, default OFF: rounding changes, so the user decides about adoption. Gate/up first if you can do only one tonight.
- COORDINATOR 22:23: UPDATE 77, read DIAGNOSIS.md. See DIAGNOSIS.md, P2. Your lead is now clunlock.
