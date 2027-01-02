# Audit of merge4 at 0ea964d5 (build merge4e), clrace3, 26 Dec, CPU only

**VERDICT: PASS for 0ea964d5, chatfast4_read.py and the class "placement". No P1, no P2, four P3. The free card memory with 8-bit reading is still DERIVED; the planned run has to measure it.**

Answers to the six questions
1. Slots. READ: only cold groups of 18 experts take slots, at most two groups are leased at once, the permanent experts take none. So 36 full slots are always enough. MEASURED on stand-ins (own program, 16,000 steps of six groups, two groups held at once, guesses under way): 36 full + 56 small refuses 0 of 1,728,000 requests; the counter-check 35 full + 57 small refuses 7,200.
2. Memory. READ: after the start come the Engram matrices of the first 8-bit reading (144.2 MB), the buffers of the first drafted step, and 4 KB for a second queue if the tiles open one (its other buffers are host memory). Nothing else found. 87.9 MB left on card 0 is DERIVED: no chat with 8-bit reading was ever run with the memory readings. The limit of 64 MiB is a rule; the physical end is about 520 MB further, so a miss is a FAIL of the run and no crash.
3. State file. READ: it holds nothing about slots. test_chat_save covers 36 against 92 and 140 on stand-ins.
4. Line SPEC STACK. True. P3: "matrices normal (not set, VJ_IQ_CACHE_SLOTS is named)" gives the reason of the slots for the matrices too.
5. VJ_SPEC_STACK=off. READ: as 746a6dad, slots are still given back between chats. check92.log: dry runs equal.
6. Merges. `git merge-tree` of all four merges gives exactly the committed trees, 0 conflicts.

Checks run
- Tree clean; the three objects built anew are equal to merge4e, iq linked from its objects is equal.
- spec_stack, spec_room, chat_run (713), chat_save (226), spec_pass, host_cpus (54), fixed_steps, step_trace (30), ram_two_sizes: all PASS.
- 7 own planted faults, all caught: split, p8 split, off, p8 set, windows, holder by test_spec_stack; Engram matrices not counted by test_chat_run (test_spec_room does not see that one, it is not its job).
- readers.sha256 fits. chatfast4_read.py test: PASS, 32 cases. READ: chats 1 to 3 go to the unchanged reader, chat 4 is judged by itself, a chat 4 without time is NOT TESTED (exit 3) and never a PASS, a fault beside it stays FAIL. I planted no further faults of my own in it.

Class "placement" (step_model.py, lessons.py, STEP_HISTORY.json)
- 28 tests of step_model and lessons PASS. Kernel factor for a forecast 0.641, chain 0.882: chat-auto-1m no longer moves them.
- READ: the other KINDS in the gate (outcomes.py, general.py, radical.py, schema.py, card_gate.py) are lists of their own. merge_gate.py and lessons.py read the class only through predict().
- Is the name a good enough sign? Yes for now: seven proofs carry it, all of them slots. A proof could always name its `kind` itself, so the name opens nothing new. P3: an operation called *_expert_slots under 10 us per layer escapes the zero of small kernels.
- P3: the factor 0.558 is measured against the first forecast 3,435, not against the 2,040 booked at the gate (1,916 / 2,040 = 0.94). A new proof that already carries the 0.56 is cut twice: chat-slots92-1m books 1,540 and is priced 859. That errs on the safe side; the entry should say it.
- P3: one entry. Range 0 to 1 is shown, right so.
