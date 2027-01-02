# Second look: 6c8f7534 on iq1m/clprefill-scoreboard (parent 9fa4a7b0, build draft10), only that difference
I found no text of the first audit of 9fa4a7b0 in the work folders of clctx and clprefill; the findings are taken from clprefill's NOTES.md ("P2 of the audit"). scoreboard.py is not in this commit and was not looked at. CPU only.
- Scope: one condition in tools/iq_prefill_decode.cpp, one test. No kernel, decode or default changed (READ).
- VJ_SPEC_PACED=0: with draft9 the dry run printed the three PACED lines, and without VJ_SPEC_PROMPTS it even refused. draft10: no line, not refused in either case. Unset, 1 and 2 as before (2 is refused). The condition is the one of paced_places().
- score.sh still refuses `short` when the texts would be read without rests (0 or unset), also with draft10.
- Rests of the first reading: test_spec_pass passes. Planted: no rests = caught (28 looks against 27), every second one missing = caught (44).
- P3, no change needed: the test has room for 4 lost looks (clean 60, wanted 56), so one missing rest among 29 is not seen, though the message says "each of its 29 steps". The rest "before the text" removed is not seen either; the look before step 1 does the same work.
- Build: code of iq_prefill_decode.o compiled from 6c8f7534 here = draft10 byte for byte (285,065 bytes); all other objects are the links of draft9.
VERDICT: PASS
