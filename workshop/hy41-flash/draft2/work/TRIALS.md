# Trials of lane draft2 (all CPU so far; accepted lengths from three texts, 113 to 294 anchors, below position 340)
- LESSON 12-25 rows5: the traced arm must be the last of the load; mine was base, so the merged pass has no trace.
- HOLDS out + ffn_out + attention half in one launch for 4 rows: 7.9 ms a pass MEASURED (forecast 8.67).
- REFUTED Going on with slots 4 to 7 of the old seven-row draft (= draft on a guess): 1 to 8 % slower. The guess holds at 20 / 40 / 21 % of the anchors (English / code / tool call).
- REFUTED n-gram drafts (prompt and text so far): match of 2 to 4 tokens up to 9 % slower on nearly every setting, 6 or more about 0. Texts that repeat a long prompt are untested.
- REFUTED base logits only for ids below 24576: drops 7 to 11 % of the accepted tokens.
- REFUTED tail for the 4 best candidates at once: 165 tok/s against 169 for the serial tail in halves (ESTIMATE).
- REFUTED leaving out a layer, accepted of 3 (English / code / tool call): all layers 1.592 (q8) / 1.946 / 1.858; without layer 4 1.231 / 1.599 / 1.504; without layer 3 1.330 / 1.609 / 1.566. without layer 2 1.228 / 1.520 / 1.549. Layers 1 and 0 not finished.
- HOLDS Q8_0 weights (see NOTES). Q4_0: 1.588 / 1.925 / 1.805.
- HOLDS int8 screen of the base logits with exact rows (see NOTES).
- LESSON 12-25 rows1 to rows3, three card loads (about 96 s each) for errors the CPU could have shown: a stand-in must refuse what the runtime refuses (rows1), and must not write results itself (rows3). A test must fail on what it does not know, never skip it.
- REFUTED experts once per pass (list + gu_rows + down_rows) as a win in all formats: bits equal in five formats, but simulated 66 to 89 us x 1.26 to 1.38 against about 108 us for four single launches at k = 4. Only IQ4_XS could win (ESTIMATE, no card run).
12-25 15:10 list: old 17.8 us a layer MEASURED at k=4 (12.9 SIMULATED), new 3.3 SIMULATED; work/listsim/sim.log
