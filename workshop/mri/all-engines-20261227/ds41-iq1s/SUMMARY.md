# DeepSeek V4.1 Flash IQ1_S · 27 Dec 2026
MEASURED · 3 MI50, high 1725/1140 MHz, 200 W, 42f812a1 merge4f copy. 188 slots/card, p8, all experts, 191 timed output tokens after first prediction.
Short p-anne @1200: plain 72.0, drafts 76.5 tok/s. Dec 26 short_mri1: 72.1 / 71.4. Repeated 8-grams 0 / 9.78% today.
Novel pn1m @1047744: plain 69.3, drafts 68.4 tok/s. Dec 26 look1h: 67.5 / 66.3. Repeats 1.09% both. Different loads, not speed gains.
1M = 20,480-token page × 51 plus 12,288 real tokens and 192 re-read. Not a continuous million-token prompt.
Active suffix reading plain / drafter attached: 128 short 155.2 / 162.4; 192 long 88.0 / 149.0 tok/s, excluding rests and restore.
Long plain read starts at 798.9 ms vs stamped 46.2 ms: control-only excess unlocated, not negative stamp cost. Remaining 186 tokens: 134.5 tok/s DERIVED.
Inner step stamp deltas short plain/drafts +4.12/+2.41%, long +2.18/+1.44%. Draft steps matched 131/131 and 152/152; short plain exceeds 3% noise bound.
Stamped vs control IDs identical per mode. SPEC-EQUAL between plain and drafts fails at indices 113 / 102; logits not retained, near tie not established. Prior traces also differ.
DERIVED gaps µs/output token · long drafts: posts/mix/prepare 1048 (post_y 543), routed gate/up 917, uncovered host 880, attention core 821, index 793.
Short drafts: posts 1229, gate/up 1156, Down 986, attention 683, uncovered 566. Modeled 842 GB/s + launch/compute bounds; not independent savings.
Long: 150 proposals, 1.257 tokens/step; draft wait 2095 µs/proposal vs RAM wait 910 µs/output. Card 0 active 87%, peers 68/68%, including no explicit peer waits.
773 windows · 1,737,800 launches · 119 symbols. Steps reconcile to unstamped inner clocks, excluding outer bookkeeping. Raw SPEC TRACE written count includes extra prompt windows.
No exported intra-kernel times or dynamic instruction counters. Static ISA includes padding. No SIMULATED speed claims. See mri.html and CHECKS.txt.
