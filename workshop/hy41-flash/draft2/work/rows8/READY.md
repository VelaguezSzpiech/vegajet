# draft2 / rows8 READY for one card run (exactness + speed of @rows8 on edits)

## State
- Branch `hy41/draft2-rows8` from `1e9e7784` (plus replay JUNK commit `2cee7687`), worktree
  `/srv/dev-bulk/builds/hy41/draft2/w9`, commits `1091b76d` (@rows8), `c5f577d0` (replay junk), `5f61a3d0` (status2 clear).
- Build folder `/srv/dev-bulk/builds/hy41/draft2/eng34`: `hy41_engine` sha256
  `d8176f4bb5e87168ec5800dadaba3ffe8dfd593144f9b6493c55dcc9b4f43b38`; module folder copied from eng31
  (`SHA256SUMS` verified); code lists `one-base.txt,k-attn,k-en3,k-walk,k-en3-rt,k-exp,k-one` same as eng31.
- Arm switch `@rows8` default off: requires `@k4 @spec @copy`. On a copied round whose 8 tokens fit the cache
  region it runs the two existing 4-row merged lists (rows 0..3 and rows 4..7) interleaved layer block by layer
  block in ONE submit_batch, second inbox per card, own row buffers/inputs/thresholds/results for rows 4..7,
  causal KV order (group A layer L writes cache rows pos..pos+3 before group B layer L reads). No new kernels.

## CPU proof (all done, light/heavy with timeouts)
- `draft2/work/rows8/replay-editsj2.log`: JUNK=1, SLIDE_K=66, edits.i32 300 tokens, @rows8 arm:
  rc=0, `address check: 29871 launches PASS`, 0 downloads of junk on all 3 cards,
  `MEASURED ROWS8 first 8-row pass at position 466: 1034 launches per card` (< 1984 per un-flushed window;
  doorbells every 24 launches), SPEC8: 36 rounds with 8 rows, all 7 drafts accepted in the stand-in.
- `replay-two1.log`: both arms (O8 plain and O8@rows8) in one load, JUNK=1, edits 60 tokens:
  rc=0, `address check: 50340 launches PASS`, `EXACT case edits ... 0 of 1557 best logits differ`,
  0 downloads of junk on all 3 cards, ROWS8 1034 launches/card, 6 rounds with 8 rows.
- `replay-base1.log`: plain arm alone (default off, no @rows8, row_sets=4), JUNK=1: rc=0,
  address check 20469 PASS, 0 downloads of junk.
- `rows8-verdict.py --selftest` PASS; verdict tested on a copy of the real base12a log with both entries
  (278.9 -> 300.0 tok/s -> exit 0 KEEP; 278.9 -> 280.0 -> exit 4 OUT; malformed -> exit 3 INVALID).
- Audit of every kernel/buffer stopping at 4 and the cheap-form comparison: `rows8/NOTES.md`.

## Exact command line (coordinator only; this script calls card.sh -m exact; I never ran it)
    /srv/dev/projects/hy41-flash/draft2/work/rows8/rows8-run.sh rows81
It waits for cards <= 50 C, verifies mod SHA256SUMS and engine sha256, runs ONE load, cards 0,1,2, -t 180:
    eng34/hy41_engine ... --arm "$O8,$O8@rows8" --case edits:.../edits.i32:300:
Entry 0 = plain release arm O8 (same build), entry 1 = O8@rows8 (edits only, 300 tokens each).

## What it decides
1. Does the committed text of @rows8 equal plain decoding EXACTLY on edits (tokens, and best logits bits
   of all 2277 positions against release reference cards/base12a.log hash 0540d1cad8cc75a3 and entry 0)?
2. Is @rows8 measurably faster than plain on edits (MEASURED SPEC tok/s entry1 vs entry0)?

## Forecast (DERIVED, honest)
- Exactness: expected PASS (both groups run existing 4-row kernels; causal KV order; 0 differences expected).
- Speed on edits: 48 rounds (34 with 8 rows) vs 78-80 rounds; draft steps stay 13 (copy rounds have none);
  the 8-row round costs ~2x a 4-row pass and verifies 329 vs 309 rows -> forecast only +0 to +4 % tok/s
  (roughly 280..292 vs 278.9), could be within scatter/slightly slower. True 8-row weight-sharing kernels
  would be much larger but are not in this cheap form.

## Pass / fail rule (rows8-verdict.py)
- INVALID (exit 3): missing entry/line, address check not PASS, fault/NaN, >1984 launches/card, no 8-row round,
  tokens != plain base12a, BITS hash != 0540d1cad8cc75a3, or EXACT line not `0 of 2277 best logits differ`.
- KEEP (exit 0): exact above AND speed >= +1.0 % vs entry 0; @rows8 may then be enabled on purpose.
- OUT (exit 4): exact above but speed < +1.0 %; keep @rows8 off (default already off), report measured numbers.
