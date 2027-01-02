# Look at the merge 746a6dad (chat save 7381bece + margin check 399a9184)
26 Dec, clprefill. CPU only, read only, no card run.

VERDICT: PASS for the fast-forward of staging. No P1, no P2, one P3.

| Question | Result |
|---|---|
| Every line of both sides kept | READ + TESTED: in all 8 files the change of each side equals the change the merge makes on top of the other side. Only tools/iq_chat_run.hpp has lines solved by hand: save side 66 of 66 changes identical, margin side 8 of 8 (one differs by the place of a space) |
| Outside tests and tools | core/, ops/, models/, planner/, include/ equal 7381bece |
| Order | READ + TESTED: saving behind each message, state check behind the chat, same-chat comparison, margin check behind the last chat, tables, end verdict (a failed save counts) |
| Normal chats | READ + TESTED: without VJ_CHAT_CHECK only empty lists and one look at the environment are new. VJ_CHAT_PARTING without the check is refused (rc 2) |
| Tests of both sides on the merge | test_chat_run 671 checks, test_chat_save 222, test_spec_room 20, test_iq_text_weights 4, test_spec_pass 86: all PASS |
| Both sides in one program (own test) | 711 checks PASS: same answers with and without saving, one margin line, order as above, a failed save is still told behind the margin check |
| Own faults on the merged lines | 5 of 5 caught: table before the margin, always on, failed save not counted, margin dropped (own test); text taken after the answer (not by my test, by test_chat_run with 11 checks) |
| Chat-save reader | its test on the merge PASS, 53 faults refused; the added margin lines do not change its result |
| r1_read.py | 55 cases PASS with the merge's sources; ms1_r1c PASS, ms1_r1b OPEN as expected; accepts a margin line printed by the merged program |
| Launch lists | 36 of 36 byte-identical to 7381bece (1 to 6 rows, three places, both matrix forms); the list programs are identical too |
| Whole program | compiled and linked from the merge; dry runs with the real files: chat rc 0, save + check + place rc 0, bad place file rc 2 |

P3 (no repair needed now): if the margin check stops with a hard error, the final error text does not name an earlier failed save. Its NOT SAVED line is printed and the program still fails.

Not shown: anything on the cards for the merge itself.
