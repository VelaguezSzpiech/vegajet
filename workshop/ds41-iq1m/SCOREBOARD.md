**WARNING, 26 Dec 19:26: two of the seven places are LOOPS of the model (words1m, wordsshort, MEASURED): pn1m@1047936 repeats 67 % (plain) and 70 % (drafted) of its 8-word pieces, p-trial 22 and 27 %. Repeats are easy to draft, so 81.9 and 84.9 are too high.
Provisional, DERIVED: 1M about 76.3 (pn1m@1047936 without its repeats 67.2 instead of 88.2), short about 78.4 (question text q-trial, 86.9 in one pass, instead of p-trial). Plain speeds are not inflated by this. The old rows of the table hold the same loops: read them as comparisons, not as levels. The two places are being replaced (rule: 10 % or more repeats in the plain pass).**

# Scoreboard: real prose only (user order, 26 Dec). MEASURED 26 Dec 13:42, tok/s, the draft model writes freely, means of ms per word. plain / drafted
| | short: 1,200 words, 3 novels | 1M, tail = 3 arXiv papers | 1M, tail = a novel | 1M, both |
|---|---|---|---|---|
| old default (tag staging-before-dec2) | 66.4 / 71.8 | 45.0 / 50.7 | 45.4 / 50.7 | 45.2 / 50.7 |
| default until 26 Dec 15:5x (tag staging-before-stack1), 36 slots | 68.0 / 76.1 | 57.6 / 75.8 | 58.4 / 67.5 | 58.0 / 71.4 |
| whole stack (188 slots + p8) = DEFAULT of --spec with drafts in staging since 26 Dec 15:5x | 75.2 / 84.9 | 68.1 / 88.0 | 68.8 / 76.5 | 68.4 / **81.9** |

Each 1M text: two places on ONE built state (20,480-word man page text x 51 + 12,288 words of the tail). Drafted per place, whole stack: papers 90.5, 85.6; novel 67.6 (1.27 words per step, plain 67.4 = drafts bring nothing), 88.2 (2.02). Short, whole stack: p-trial 116.5, p-anne 75.6, p-immensee 73.9 (plain 75.5).
RAM fetches per word / wait ms at 1M, drafted: papers old 10.8 / 2.9, new 10.9 / 2.9, stack 3.4 / 0.9; novel old 11.5 / 2.9, new 12.7 / 3.2, stack 4.0 / 1.0.
Limits: 192 words per pass; the old default has one pass per place (plain = first pass); stack in another load than the defaults; no text of 1M words was ever read. Logs: score1m_*, score1n_*, scoresh_*(_r); reader clprefill/work/scoreboard.py (completeness per text since 12:3x, changed after the first runs).
