# MTP and host timing screen

**No new 0.5 ms/step lever is supported.** These CPU calculations use the owner's sparse7 logs, with all ten sessions active at 250K and 256 generated tokens per session. The table shows means in ms/round. Gap is the elapsed time between successive STEP timestamps minus the current verifier and draft fields. It is outside reported decode time.

| Mode | Width | Rounds | Verifier | Draft | Gap |
|---|---:|---:|---:|---:|---:|
| Q8 FP16 policy 5 | 15 | 210 | 15.302 | 0.893 | 0.151 |
| Q8 FP16 policy 5 | 20 | 91 | 18.035 | 1.076 | 0.147 |
| Q8 FP16 gated K1 | 15 | 208 | 15.317 | 0.884 | 0.143 |
| Q8 FP16 gated K1 | 20 | 112 | 17.660 | 0.878 | 0.144 |
| INT8 exchange policy 5 | 15 | 192 | 14.688 | 0.890 | 0.160 |
| INT8 exchange policy 5 | 20 | 121 | 16.809 | 1.138 | 0.150 |

The draft field includes CPU time owed by the preceding commit, its deferred KV append, the next MTP block and shortlist, submission and any second draft. The 324 Q8 gated K1 rounds averaged 0.882 ms. Four with zero preceding append rows averaged 0.639 ms, giving an approximate 0.243 ms append contribution. All twelve initial draft calls ranged from 0.608 to 0.645 ms. These are elapsed-time proxies. There is no separate per-stage MTP GPU profile in sparse7.

The Q8 FP16 M20 fixed replay averaged 16.406 ms wall versus 16.025 ms maximum rank span. The 0.381 ms difference includes recording, queue submission, completion and differences between separate 32-step wall and 12-step profile samples. It cannot all be credited to CPU recording. Real M20 uses different histories and routes, so subtracting that replay profile from the 18.035 ms real M20 time would overstate host costs. The INT8 replay difference of 0.517 ms is subject to the same issue. There is no matching M15 profile.

The unchanged ten-lane CPU planner took 0.077 ms median locally. Eliminating even this entire cost plus the Q8 replay difference would give 0.458 ms, with planner time outside the reported metric. MTP disables record-ahead. Exact row counts and positions depend on the draft results. Reusing the raw recorder would risk advancing the hidden-bank index and peer epochs before the step is known.

The Q8 rank-1 output head takes 0.578 ms at M20. The next draft needs its selected tokens and accepted hidden rows. Only the provisional append can start ahead of that decision, using isolated scratch, then committing accepted positions exclusively. Even making every append free would recover about 0.243 ms. Precomputing extra rows can also change the eight-row projection dispatch threshold. No proposed combination has evidence of recovering 0.5 ms while preserving state and arithmetic.

Run `python3 -B trace.py` and `bash run` here. The replay reconciles all twelve runs' reported draft and decode totals. The local calibration uses the unchanged conf.hpp planner on synthetic reach probabilities with the same compiler and optimization level. No hardware job or engine change was made.
