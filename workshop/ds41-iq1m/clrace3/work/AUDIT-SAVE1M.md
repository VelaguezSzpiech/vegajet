# Audit: save a chat at 1M (clctx/work/chatsave: save1m.sh, save1m_read.py, filetime.cpp; program 7381bece)
26 Dec 2026, clrace3. Read only, CPU only. Nothing of clctx was changed or run on its files; filetime was read, not run. No large file was written.

## 1. Can a bad run pass?
- MEASURED: self-test 65 of 65 faults refused. 17 logs with own faults: 8 refused (ONE or TWO joined twice, THREE = TWO, cut line, KL nan, no time for the check, drafts taken back only in message 3, no PASS line). 9 pass; none of them hides a wrong saved state:
  KL or gap below 0 (cannot come from the program); `context A to B` of a message not compared with the place in its `read` line; lines of a second chat (these jobs have one); free text such as "reset" or "failed" without FAIL (the program then ends with rc not 0, and `read` asks CARD-LOG.tsv); THREE with another message or steps taken back (no rule asks for it).
- MEASURED: the reader's patterns, counted on real card logs. chatsave_one / chatsave_two (same program): state 3 / 2, file 1 / 0, read 3 / 1, message 3 / 1, steps 3 / 1, saved 1 / 0, goes on 0 / 1, memory chat1-message3 1 / 0, lowest 1 / 1, one PASS line each, no forbidden word. ms1_r1 at 1M (older program): the message line `six words a step, 0 tiles` and the check line `from the kept state at 1047552 on` match.
- READ: every wanted line is printed in this mode. ONE prints no `loaded` line because p1m is no .chat file; the reader expects that. `chat1-check` needs the rule value, which is set (2).
- The distribution of THREE is not judged, only its state. The reader says so.

## 2. Must ONE and TWO read the 22 words with equal bits? Yes
- Step cuts (READ, read_six): 6 words, the last step the rest; only place and number count. The clock can stop or pause the reading, never cut it differently. Both begin at the saved place, with the same last answer word, the same end word if needed, then the 22 words.
- Main model (READ): put() restores windows, rows, keys, remainders and the cursor; the index mask is 0 after every finished step (check_boundary), so nothing else is carried over. Rows of rejected drafts lie behind the end and are not scanned. The rules `state` and `cards` prove the equality before the reading.
- MEASURED, small: chat 1 of chatsave_one / _two (answers without drafts, tiles): distribution ffae5606..., first draft 93f86144... equal. NOT yet measured: the same behind drafted answers, and with six words a step. This job is the first such test.
- Expert slots (READ): the same weights and kernels from a slot or from RAM; what lies in the slots differs between ONE and TWO. MEASURED earlier at p1m: the same steps repeated were bit-equal in 191 of 191 rows, once with 36 and once with 64 slots. The two slot counts were not compared with each other; both jobs here use the same setting.
- Engram: rows depend on the words only; all words are in the file and compared.
- Draft model: ONE gave its rows in the cuts of its steps, TWO gives the last 128 at once. MEASURED in chat4win: rows given again in other cuts, four places, probabilities 0.0 apart.
- So a FAIL of `read` with `state` and `cards` PASS is a real finding, not a matter of step cuts.

## 3. Words (DERIVED, 100 words per answer is a hard limit in write_on)
| end of | text at most | last limit asked | room |
|---|---|---|---|
| ONE, saved | 1,048,084 | | |
| ONE, message 3 with answer | 1,048,207 | text + 108 <= 1,048,576 | fits |
| TWO, saved | 1,048,207 | 1,048,084 + 22 + 264 = 1,048,370 | 206 |
| THREE | 1,048,339 | 1,048,207 + 31 + 264 = 1,048,502 | 74 |
All fits, also with every answer at 100 words. A fourth part would not start.

## 4. Page cache and deletion (READ)
- drop() opens FILE.chat and FILE.chat.rows, no links, and drops only these; mincore checks it, below 1 MB or nothing is submitted (pipefail). The dry run comes before it, and card.sh, preflight and fault_gate do not read the two files. The time from the drive is that of the CPU tool; the program does not print its own.
- Deletion: only --remove, only after PASS of all rules, only the path in the logs, no links, both marks compared. `trial` and `make` refuse a name that is taken, before their clean-up is armed.
- Files that STAY by design: after FAIL, or if THREE is left out (`read` wants three logs). Then 948 MB lie in saved/far1m.chat and .rows until somebody removes these two by name. A kill inside the first save leaves .rows alone, and the next ONE refuses to start.

## 5. 300 s
- MEASURED at 1M: comparison of all rows on three cards with the host 1.58 to 1.75 s (20 times, from row 0, the same call). First save 4.3 s, 21.8 s with a busy drive (old code). Load 2.3 s cold.
- MEASURED: ms1_r1 with one chat at p1m, its check and two short chats: 73 s weights + 2.5 s kernels + 63 s work.
- ESTIMATE: ONE 130 to 160 s, TWO and THREE 95 to 120 s. More than 100 s stay before the program's own limit of 285 s.

## Notes, none blocks the run
- N1 `drafted` can refuse a GOOD run: an answer that ends by itself after a few words may have no step with words taken back. Then read the log, do not repeat the run blindly.
- N2 If TWO breaks off after its save, the file has two pieces and a second TWO fails the rule `1 piece`: begin again with ONE.
- N3 If THREE is left out, clctx needs a `read` for two logs, or the files are removed by hand.

VERDICT: PASS for the card run, in the order one, two, three; N1 to N3 are for reading the result and cleaning up.
