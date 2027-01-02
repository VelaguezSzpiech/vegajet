# Whole draft step: tail3 (first three decode slots only)

Baseline whole9 best6 MEASURED 3972 short / 4674 long. Decode tail is 7 sequential slots x ~158 us
(COST: embed 2.1, lc norms 21, lc gate/up 44, lc_down 6.6, silu 1.9, small ar 8.5, head 41, conf 7.7,
pick 25). FFN VERIFY-PLAN measured accepted lengths 2.08 English / 3.05 code; useful drafts are first 3
chosen by confidence, so verify uses bonus+3 (k<=4).

Change: build_launches with ArmSw.tail3 skips every tail op from the first EmbedKA with slot >= 3;
the backbone (42? draft 5 layers + full 7-row hidden/cache/base logits) is unchanged and the first three
slot launch groups are an identical launch prefix (503 -> 383 launches per card stamped+plain in the
address test). No kernel arithmetic or precision change.

Forecast: 4674 -> 4044 us (4 slots x 158 = 630 us saved; short forecast 3342). Refuted if <200 us faster
at pos2048, first3 tokens differ, cards disagree, or stored-row verify fails. Verification after card:
tools/hy41_draft_verify.py --slots 3 on tail3 dump; hidden all 7 rows; conf/tokens first 3.

RESULT whole10 (05:20 MEASURED, cards/whole10.log): cur 4575.0/5474.0; best6 3880.7/4599.1; best6+tail3 3255.4/3975.5 us.
tail3 saved 625.3 short / 623.6 long vs best6 (forecast 630 held); absolute long 3975.5 vs forecast 4044 (1.7% faster, baseline run 4599 vs 4674).
First3 tokens 3/3 ref all cards; strict stored-row VERIFY PASS (work/verify_whole10.log) case0 tail3 hidden1.222e-6 conf4.089e-7; case1 hidden2.034e-6 conf1.685e-7.
SLOTMEASURE tail3 first token known ~348/364 us before step end (stamp-based), second ~179/171 us; full7 slot0 ~1015 us.
