# Smarter quantization for DS4.1 on MI50: less quality loss at Q2 speed

Started 2026-12-21 at the owner's request. Status: research and offline work; nothing here is promoted.
Labels: SILICON = measured on our cards, OURS = measured offline on our weights, PUBLISHED = someone else's result on other models, OPEN = untested here.

## Where we stand
- T3 (3 bits per weight, routed experts) is production. It streams at only ~0.49-0.50 of HBM2 peak because unpacking is compute-bound (SILICON).
- Q2 = VJ_Q2G64, 2.25 bpw: levels +-1, +-3 and one FP16 scale per 64 weights. Raw decode 85-92 tok/s against 65-68 for production T3 (SILICON, host not idle), about +34%. Vocabulary KL is not measured yet.
- Q2 is ALREADY a mixed layout: only the routed experts are Q2. Dense layers, attention and shared experts keep their higher precision.
- The weights are ALREADY rotated with a signed Hadamard transform, the "incoherence" idea of QuIP.
- With this scalar code 10.67% relative error (9.72 dB) is the proven optimum on the sample (OURS, `math_engine_workers/astra_q2_kl_healer/REPORT.md`). A better search for the same code cannot help. A better CODE, a better TARGET or a better BIT BUDGET can.
- Q2 was made from T3, so it carries two rounds of rounding.

## Options
| # | Idea | Bits | Evidence | Main risk on MI50 |
|---|---|---|---|---|
| 1 | Trellis code (QTIP, EXL3) in place of the scalar code | ~2.0 + scales | PUBLISHED: Gaussian error 0.0733 at 2 bits, against our 0.1067, about 31% less | Decode per weight. T3 shows an expensive unpack can eat all the gain. EXL3's author says low bitrates are not yet memory-bound on his kernels |
| 2 | Refit Q2 from the original weights, not from T3 | 2.25 | OPEN. Same kernel, same speed | Gain may be small |
| 3 | Fit against outputs, not weights (GPTQ, GPTAQ, YAQA) | 2.25 | PUBLISHED: YAQA ~30% less error than GPTQ-style. OURS: an activation-aware refit raised pooled output quality 10.1 -> 16.8 dB, but the median expert stayed near 6.5 dB | Needs real per-layer expert inputs |
| 4 | Extra bits only for sensitive experts (MoPEQ, MC#, GEMQ) | 2.3-2.6 | PUBLISHED: rank by sensitivity, not by how often an expert is used. OURS: protecting by frequency transferred poorly | Two formats in one layer; mixed dispatch cost |
| 5 | Lattice / vector codes (QuIP#, AQLM) | ~2 | PUBLISHED: QuIP# close to QTIP speed on NVIDIA, AQLM less than half | Table lookups are slow on gfx906 |
| 6 | Short training of scales or experts against the T3/original model | 2.25 | OPEN | Compute time |

Options 2, 3 and 6 keep the existing kernel, so they cost no speed. Options 1 and 5 need a new kernel. They can be combined.

## Rules for a result
- Quality counts only as live teacher-forced KL over >= 4,096 tokens (q1 <= 0.010, q2 <= 0.020, q4 <= 0.035 nats). Weight dB and proxies are for choosing candidates.
- Speed counts only on the cards. Judge a new code by decode operations per weight first (Q2 0.67, T3 2.5 lane operations per weight).
- Log every attempt below, including the ones that fail.

## Results log
(empty)

## Sources
- QTIP: https://arxiv.org/abs/2406.11235
- EXL3 format: https://github.com/turboderp-org/exllamav3/blob/master/doc/exl3.md
- Independent 2-bit comparison (Bielik-11B): https://arxiv.org/abs/2603.04162
- YAQA: https://arxiv.org/abs/2505.22988 ; GPTAQ: https://arxiv.org/abs/2504.02692
- MoPEQ: https://arxiv.org/abs/2509.02512 ; MC#: https://arxiv.org/abs/2510.10962 ; GEMQ: https://arxiv.org/abs/2605.23078
Read from search summaries on 2026-12-21, not from the full papers.

- 2026-12-21 23:56: scalar Q2 (VJ_Q2G64, 2.25 bpw) measured live against T3 on 4,096 tokens: KL 0.228, top-1 84.7%. FAIL on all tiers. Any new 2-bit format must beat this by about 6.5 times to reach the loosest limit.
