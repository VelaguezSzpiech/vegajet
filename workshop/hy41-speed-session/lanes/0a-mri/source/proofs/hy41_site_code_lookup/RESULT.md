# Result, 2026-12-25 03:07: exact, but not proven against its 200 us line

MEASURED ffn/work/cards/pack_ab2.log, stopped by the heat guard (junction 82 C) before the last three cases. 0 best logits differ in any compared case.

| case | cards, us | whole token, us |
|---|---|---|
| short, today (@old), 2 rounds | 9320 / 9339 | 10486 / 10601 |
| short, new lookup | 9316 / 9317 | 10440 / 10446 |
| short, new lookup + tails before sites (@site) | 9176 / 9191 | 10364 / 10322 |
| 1200 tokens, today | 9921 | 10315 |
| 1200 tokens, new lookup | 9908 | 10230 |
| 1200 tokens, @site | not measured | not measured |

The whole-token gain is 122 and 279 us in the two short rounds. At 1200 tokens only tails everywhere were measured (pack_ab1: -192 us on the cards).
