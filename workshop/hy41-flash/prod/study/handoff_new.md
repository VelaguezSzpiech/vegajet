# Hy4.1 Flash: ONE production engine, `vegajet-hy41` (2026-12-27)

**Run it: `vegajet-hy41`** (uncensored, 1,048,576 tokens, drafts on; `--stock` for the original weights). Chat page http://127.0.0.1:8100, programs http://127.0.0.1:8100/v1, model `hy4.1-flash`. Ctrl-C ends it.
Installed: `/srv/dev/opt/vegajet-hy41/current` (README.md and source.tgz there). Source: worktree `prod/src`, branch `hy41/prod`. Nothing pushed.
Fallback, unchanged: `current/merged` (stock) and `current/unbound` (uncensored), both 2,048 tokens at most.

## What it can do (MEASURED on the real launcher, uncensored, one run each)
| Text | Facts found | Reading | Raw, tok/s | With drafts, tok/s |
|---|---|---|---|---|
@TABLE@
Short texts (240 or 160 words): all ten answers word for word equal to `current/unbound`. Drafted text equals raw text at every length tested.
Long answers are limited by heat: 1,500 words in one go 146, the next one 139 tok/s with drafts, 140 and 128 raw.
Card memory 30.124 GiB on each card with the full context. Temperatures: @HEAT@. Memory error counters: none new in any run.

## How it works beyond 2,048 tokens
- Every sparse layer keeps its first 512 pools in fp16 as before; later pools are packed: 8 bits up to 262,144 tokens of context, 5 bits above. The cached latent serves as key AND value (MLA), so "K8V4" with separate keys and values does not exist here; one shared 5-bit latent with 8-bit rotary part takes its place.
- Writing: exact int8 screen of all pools, FP32 for what the bound leaves open, 511 best, unpack, the unchanged attention.
- Reading, 64 at a time: int8 score of a card's pools (5.8 ms a batch at 1M; the FP32 form took 170.9), best 511 of each card get their FP32 score, merge, attention with four heads a group. A batch takes 167 ms at 64K and 184 ms at 1M.
- Quality of the 5-bit cache against an exact CPU run, positions 2,048 to 2,559: best word equal 92.4 % (8 bits: 92.0 %, below 2,048 without packing: 93.9 %); right next word 45.6 % against 45.8 %.
- The next turn of a chat reads only what is new.
- Heat: only the guard reads the sensors. Writing slows down from 75 C (chip) or 68 C (memory). Reading: `Serve::Brake`, a regulator on the peak of the last second, breaks spread inside a batch. The guard ends the engine at 81 or 72 C.

## Good to know
- The next word is always the most likely one; temperature and top_p do nothing. One request at a time.
- A server run ends after 6 hours at most (limit of the GPU queue).
- `card.sh` got a mode `live` for this server only (old file: archive/1227-cleanup/card.sh.before-live).
- Two runs were ended by the guard at 81 C while the brake was tuned, and one test run (tf-q5) is void: an old kernel was still installed. `prod/study/inst.sh` now checks that.
- Test it again: `python3 -B /srv/dev/opt/vegajet-hy41/current/cert.py 8100 chat needle 8000` while the server runs.
- Open idea, not started: the search of the four rows of a drafted pass in one launch, as the reader does it. A row costs 3.4 ms beyond 2,048 tokens and 1.7 before.

---

