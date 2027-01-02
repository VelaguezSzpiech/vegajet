# noram lane: pruned IQ1_S without RAM, and rougher faster maths (owner said [quote removed], 2026-12-24 22:05)
**CLOSED by the owner 2026-12-25. Read ../REPORT.md first.**
- Question 1: loss of dropping the experts that do not fit on the cards. k90 = 13,839 experts (no draft model), k83 = 12,716 (with 2.4 GB per card for drafts).
- Question 2: loss of 8-bit experts (xdown trial v2, IQ1_S type only) and of 16-level attention weights (Q5_K rounded at load; kernels and speed unchanged, activations stay FP32, so int8 activations are NOT covered).
- `lossy.sh` / `lossy_all.sh`: runs N1..N4, six-row steps, original-model reference texts; read with `python3 -B lossy.py`. Dumps in out/N* are 0.5 GB per arm and text, delete after reading.
- One-row cross-check: q-ref1 (`kl.py`). Greedy answers to 60 problems: gen.sh, then check.py.
- Rule: no-RAM becomes the default at <= 0.01 nats/token against full IQ1_S and no lost test tasks. Rougher maths: report to the owner, who decides.
- CPU checks: fake_w4 on four real tensors PASS (<= 16 levels, headers untouched, noise/signal 0.8 %).
- src/ is uncommitted on branch iq1m/noram; includes the xdown trial diff 26c75802..ab74c676 (core, cmake, ops).
- `fullb` repeats `full` in the same process: its difference is the noise (coordinator: greedy decoding repeats only 57 of 96 tokens). Loading takes 130-180 s of the 300 s limit; q-ref1 ended at that limit.
- RESULT N1+N2 (2026-12-24 23:27, six-row path, 4 x 1,024 tokens; `per.py`): repeat of full: loss -0.0005 +- 0.0006, so noise is small here. k83 against full: code +0.0105 +- 0.0066, prose -0.0046 +- 0.0023, technical +0.0039 +- 0.0090, together +0.0033 +- 0.0038; chat loss -0.136 but KL to the original 0.58 -> 0.71 (+0.125 +- 0.041), so chat moves away from the original. No chat text was used to choose the experts.
- The q8 arms of N1/N2 are INVALID: the 8-bit kernels load only if the switch is on at start (bit-identical to the exact arms). Fixed in lossy.cpp, repeated as N5.
- Chat needs experts no placement expected (`routes.py`, first 329 chat tokens of full IQ1_S, DERIVED): choices outside the cards k83 12.2 %, k90 7.7 %, S315 8.1 %, clmri S315_all 7.6 %; code 1.2 / 0.5 / 0.8 / 0.4 %. The simple 36-slot model counts 107 experts per six-row step for k83, the run itself moved 68 there (19 later in the text). S315_all leaves no room for the draft model.
- Results go to the new coordinator session <session> (since 2026-12-25). Failed runs need `VJ_LANE=noram card.sh explain NAME "cause"` before the next one.
- N3 (23:57) failed at load: gen/ was generated before the xdown kernels were in hsaco_gates.txt. Rebuilt with gen2/, checked with tmp/gate on hs_q8. To be repeated by lossy_next.sh.
- 2026-12-25 00:18: N4 cancelled by the coordinator in the owner audit; N3 repeat and N5 held back by me until the owner says they want the rounding tests now.
- 2026-12-25: the owner said to leave the rounding tests (N3, N4, N5) out for now.
- RESULT X1 (2026-12-25 00:23, `mix.py`, 1,024 tokens each, six-row steps, k83 on the cards, all against full IQ1_S): selection key of off-card experts lowered by 0.1 is the best mix: chat KL to the original -0.005 +- 0.009, RAM experts per step 34.8 -> 16.1, step 49.7 -> 46.7 ms; code 4.1 -> 1.3, 46.0 -> 44.0 ms, KL -0.002 +- 0.001. 0.3: chat 8.1 experts, 46.0 ms, KL +0.030 +- 0.022. 0.03: 27.4, 48.9 ms. Dropping the rarest 8 %: chat 11.9, 46.1 ms, KL +0.064 +- 0.025; dropping 17 %: 0, 44.5 ms, +0.125 +- 0.041. One text per type.
