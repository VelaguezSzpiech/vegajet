# Targets per part, 250 tok/s
Log /srv/dev/projects/hy41-flash/synth/work/cards/real24trace.log. MEASURED = in-step stamps, us per token, slowest card. Target = DERIVED budget.

## arm plain: 18181 us = 55 tok/s by stamps ()

| part | lane | measured | target | factor | state |
|---|---|---|---|---|---|
| attention matrices | attn, q8 | 4114 | 2123 | 1.9 | OPEN |
| experts up and down | balance, dsexp | 3771 | 808 | 4.7 | OPEN |
| router, shared up, routed down (ffn_in) | ffn, q8 | 718 | 294 | 2.4 | OPEN |
| routed up, shared down (ffn_out) | ffn, q8 | 1108 | 166 | 6.7 | OPEN |
| output matrix | math, kexp | 316 | 141 | 2.2 | OPEN |
| Engram weights and dense layer | q8 | 408 | 95 | 4.3 | OPEN |
| sites and exchange | ffn, flow | 2566 | 200 | 12.8 | OPEN |
| attention core, norms, index store | attn | 463 | 100 | 4.6 | OPEN |
| choice of experts, activation | ffn | 6 | 40 | 0.2 | REACHED |
| rest | synth | 4974 | 30 | 165.8 | OPEN |

