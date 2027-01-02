# READY 12-26 22:00 (lane split): tail-mode correctness run `tail_first1`

## What is built
- Worktree `/srv/dev-bulk/builds/hy41/split/long`, branch `hy41/split-long`, commit `db6c8a61` (tail mode on top of engine_v21 `2cb43c1a`).
- Engine `/srv/dev-bulk/builds/hy41/split/long_eng/hy41_prefill_engine` (same 23 modules as engine_v21, byte-equal; `SHA256SUMS.engine` checked by the script).
- One-row decode reference `/srv/dev-bulk/builds/hy41/split/long_eng/hy41_engine` built from the same tree.
- Change: prompts up to 2048 tokens are unchanged (dry run of 1920 tokens gives the same 1674 prefill + 920 decode launches and 318.5 MiB as v21). For prompts over 2048 (or any `--context` up to kMirrored = 190464): prefill batches only positions 0..2047, then one-row decode steps read the remaining prompt tokens from position 2048 on (and then `--decode-after` new tokens) on the same KV/index caches. Dry runs PASS for 2049, 2112, 2304 and 4096 tokens; the 2048+ step uses 980 launch entries per card (920 + 60 index-scan entries in the 12 sparse layers), max window 897/1900.

## Exact command line (coordinator only, lane split)
```
VJ_LANE=split /srv/dev/projects/hy41-flash/card.sh -c 0,1,2 -t 180 -m exact \
  -d "Checks that a 2112-token prompt read in batches up to 2048 and one token at a time after gives the same 16 next tokens as reading it one token at a time throughout" \
  tail_first1 -- /srv/dev/projects/hy41-flash/split/work/long/run_tail_first.sh tail_first1
```
Start at 50 C memory or less (the script refuses above 50 C before loading). One card allocation, two weight loads inside the script.

## What it decides
Whether tail mode (batched prefill 0..2047 + one-row decode tail over the 2048 boundary and the index scan) gives the same continuation as the production one-row decode engine on all 2112 prompt tokens. The script runs:
1. tail engine: `--context 2144 --batch 64 --allow-large-batch --decode-after 16 --case prompt:p2112.i32`
2. reference: `hy41_engine --context 2144 --case prompt:p2112.i32:16:`
Logs: `/srv/dev-bulk/builds/hy41/split/long_eng/run_tail_first/{tail,ref}.log`; card log holds READ/NEXT/case lines and verdict.

## Forecast (DERIVED)
- Reference: 2128 one-row steps at about 6.7 ms = about 14 s.
- Tail: 2048-token prefill at about 541 tok/s = 3.8 s, plus 64 prompt-tail + 16 generated = 80 decode steps; if they cost the 31 ms measured for `decode_after` in ends26a, about 2.5 s; total about 6.3 s.
- Two loads at 27.9 s each = 55.8 s; whole run about 77 s wall (timeout 180 s). Heat: two loads back to back; junction should stay below the 81 C seen in ends26a.

## Pass / fail rule (fixed before the run)
PASS = script exits 0 and prints `TAIL CHECK PASS`:
- both programs rc=0, no `FATAL`, no `DIFFER`, no non-zero status / timeout on any card;
- tail log has one `READ prompt:` line, one `NEXT 16 TOKENS prompt:` line with exactly 16 token numbers, and a `case prompt decode_after 63 (pos 2111` line (tail reached position 2111 through the >=2048 decode path);
- reference log has `case prompt: 2112 tokens in, out:` with exactly 16 token numbers;
- the 16 token lists are equal element by element, and the READ line's `next token` equals the first of them.
FAIL = any of the above missing or any token differs; inspect `run_tail_first/{tail,ref}.log`. Exit 4 = cards hotter than 50 C before loading (not a result; retry cooler).
