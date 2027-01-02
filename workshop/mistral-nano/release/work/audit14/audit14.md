## Findings — `4111f32`

**P0 — Literal reasoning markers can corrupt answers. Reproduced on CPU.**  
`tools/m5n/nano.py:61–67,251–253`

`message()` recognizes markers in decoded text rather than by their special token IDs. Using the real tokenizer:

- `tok.encode("Print [THINK] exactly.") + [tok.eos]` produces `(no answer)` instead of the completed answer. **New regression.**
- An unfinished reasoning block containing an ordinary-text `[/THINK]` exposes subsequent reasoning as answer content.

Both are reproducible formatter defects with valid token sequences. Their occurrence in actual model-generated answers remains theoretical. Split on special token IDs 34 and 35 before decoding.

**Audit 13 P0 — Closed for both recorded failures.**  
`tools/m5n/nano.py:51–55,59–68,205–215,249–257`

Replayed `promptcache/work/got_serve_real_4.jsonl:18,29` through the actual handler and CLI formatter. Both passed:

- Exact 1,472-token input; all 36 generated tokens preserved.
- Empty answer, separate reasoning, `finish_reason=length`, explicit CLI warning.
- Streaming and non-streaming responses correct.
- Next turn exactly matched the expected 1,514-token prompt, including `[/THINK]`, EOS and the new instruction.

**Engine and launcher — PASS.**  
`tools/m5n/vj_m5n_engine.cpp:2959–2960`; `/srv/dev-bulk/builds/m5n/nano:7–12`

The stream-error check is correctly sequenced. The r4 executable and all 33 HSACO files are byte-identical to r3. Launcher syntax and r4 wiring are correct by static inspection. The new regression test passes.

No additional hang, card-fault or data-loss defect identified. No GPU or launcher execution performed.

LOCAL USE: FAIL
