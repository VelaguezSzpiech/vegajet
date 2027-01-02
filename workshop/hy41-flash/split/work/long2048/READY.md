# READY 12-26 22:35 (lane split): batched prefill past 2048, full prompt in batches (`long_full1`)

## What is built
- Worktree `/srv/dev-bulk/builds/hy41/split/long`, branch `hy41/split-long`, commit `b2865e88` on top of tail mode `db6c8a61`.
- Engine `/srv/dev-bulk/builds/hy41/split/long2048_eng/hy41_prefill_engine` (24 modules, `SHA256SUMS.engine` and `mod/SHA256SUMS` checked by the script; `COMMIT` = `b2865e88`).
- Design (b) (reuse the release decode arm) was rejected by reading code: the fast release decode is the fused `--arm units+iq2+...` stack of `hy41/draft2-i` (`1e9e7784`), 724 commits away from this tree, with packed/joined expert weights and its own FusedBuffers; bringing it into the prefill engine is not a tail-step change but a merge of the whole decode engine and its weight packing. Its `slice` path does handle `sel` at pos >= 2048, so it is possible later, but not in this window and slower than (a) beyond 2048 (6.7 ms/token vs about 2 ms/token).
- Design (a): `ops/kernels/vj_hy41_prefill_long.hip` compiled as module `vj_hy41_prefill_long` (gate PASS: 4 kernels, max VGPR 36, 0 spills, max code 3396 B). Sparse layers from position 2048 on now run in the batched prefill:
  dense `index q` (vj_hy41_pre_diag, 2048 rows, piece 512, token-major) -> `vj_hy41_pre_long_query` -> `vj_hy41_pre_long_score` -> `vj_hy41_pre_long_pick` -> `vj_hy41_pre_long_attend`; `latents` and old `attend` are skipped; `values`, gate and out stay.
- Engine: tail-mode truncation at 2048 removed; all prompt tokens are prefilled in batches of 128 (64 for the rest). `--decode-after N` still uses the old one-row decode for the N new tokens after the prompt (16 steps here, about 1.3 s; not part of prefill speed). New buffers `pre_iq/pre_iw/pre_score/pre_sel` only when context > 2048; bounds rules for all four kernels; `check_counts`/`check_pieces` updated; new kernel names verified before the weight load.
- CPU checks, all PASS:
  - `--dry`: p1920/context2048/d-a8 stdout byte-equal to engine_v21 (`diff -rc=0`, 1674 prefill launches, 318.5 MiB/card); p2112/context2144, p4096/context4160, and both cases together at context4128 PASS on 3 cards, 1710 prefill launches/card on the long batch (was 1674, +36 = 12 sparse layers x 3 extra launches), bufs 350.7 MiB/card.
  - Junk-memory stand-in (`b152617e` tests/hy41_junk.hpp + replay, slide 600, real reads): p2049/ctx2112, p2112/ctx2144, p4096/ctx4160 all `JUNK CHECK PASS`; 0 outside-buffer address arguments (only the known relay +80 exception); zero words/copies counted; all four long kernels launched 36/36/531 times (3 cards, 12 sparse layers, 1/1/16 long batches).
  - CPU emulator (fiber SIMT, real kernel source) against direct formulas at pos 2048, N=32 rows, nh=2: query iw and rope exact/near, score, pick with ties (511 best, lower pool wins ties, own pool last), attend latents worst relL2 8.5e-7 -> `EMU LONG PASS` (log `/srv/dev/projects/hy41-flash/split/work/long2048/emu_long.log`).

## Why tail steps were 81 ms (read from code + old log)
- `tools/hy41_prefill_engine.cpp` decode_after built `StepBuilder` from `core/hy41_step.hpp`: the plain one-row reference list (`vj_hy41_dense`, `vj_hy41_expert_up/down`, `vj_hy41_attend`, ...), about 920 launches a step per card. On the long tree's `hy41_engine` reference the same plain path measured 59.95 ms median a step; in the prefill engine each tail step measured 80.7 to 80.9 ms (extra host/list work and dumps). The release decode's 6.7 ms is the fused `--arm` list (`vj_hy41_site4`, `q8_row1`, `ffn_in/early/out`, `q8s_*`, packed/joined weights), not the plain reference.
- NOTE from the card logs just before this task: old tail mode ran correctly past 2048 (`tail_first2`) but its 16 greedy tokens differed from the full one-row reference (`tail_ref1`); this is expected from batched prefill vs one-row decode rounding (prefill ways are bit-equal to each other, not to the plain decode kernels). The new run compares against the recorded old tail-mode tokens (same prefill cache up to 2048 and same math for 2048..2111), not against the one-row decode engine.

## Exact command line (coordinator only, lane split)
```
VJ_LANE=split /srv/dev/projects/hy41-flash/card.sh -c 0,1,2 -t 180 -m exact \
  -d "Measures batched prefill past 2048 with the long kernels: 2112-token prompt (16 batches of 128 + one 64-row long batch, 16 decode_after) must match the recorded tail-mode continuation, and 4096-token prompt runs 16 long batches; speed must beat the 81 ms/step tail" \
  long_full1 -- /srv/dev/projects/hy41-flash/split/work/long2048/run_long2048.sh long_full1
```
Start at 50 C memory or less (the script refuses above 50 C before loading). One weight load, two prompts in one program.
Log: `/srv/dev-bulk/builds/hy41/split/long2048_eng/run_long2048/card.log`.

## What it decides
Whether the batched long kernels give the same continuation for positions past 2048 as the old tail path (recorded `8482 587 269 4308 3625 1792 20024 101945 13 360 19866 1792 341 269 3247 4160` for p2112), whether they run 4096 tokens without a fault, and whether prefill past 2048 is faster than the old 81 ms/token tail. The script runs one engine program with `--context 4128 --batch 64 --allow-large-batch --decode-after 16 --case p2112:prompts/p2112.i32 --case p4096:prompts/p4096.i32`.

## Forecast (DERIVED)
- p2112: 16 batches of 128 at 541 tok/s = 3.79 s + one 64-row long batch (12 sparse layers with new kernels; ESTIMATE 0.1-0.3 s) = 3.9-4.1 s on the cards, 515-540 tok/s (old tail mode: 9.34 s / 226 tok/s; old tail steps were 5.2 s of 81 ms steps). 16 decode_after steps at 81 ms = 1.3 s.
- p4096: 32 batches of 128, 16 past 2048 at 400-500 tok/s: 2048/541 + 2048/450 = 3.8 + 4.55 = about 8.4 s (ESTIMATE 7.5-10 s), 410-550 tok/s.
- One load 28 s + about 4.0 s + 1.3 s + about 8.4 s + 1.3 s = about 44 s wall; timeout 180 s. TMem forecast <= 75 C (same load as ends26a with 5 s of work).

## Pass / fail rule (fixed before the run)
PASS = script exits 0 and prints `LONG CHECK PASS`:
- engine rc=0, no `FATAL`, no `DIFFER`, no nonzero status;
- p2112: one `READ p2112:` line, one `NEXT 16 TOKENS p2112:` line with exactly 16 numbers equal element by element to the recorded tail list above, READ `next token` = 8482, READ time <= 7000 ms;
- p4096: one `READ p4096:` line (4096 tokens) with `next token`, one `NEXT 16 TOKENS p4096:` line with 16 numbers, READ time <= 14000 ms;
- `case p2112 chunk 16 (pos 2048..2111, real 64)`, `case p4096 chunk 16 (pos 2048..2175, real 128)` and `case p4096 chunk 31 (pos 3968..4095, real 128)` lines exist (the long batches really ran).
FAIL = any missing or any token/time rule fails; inspect `run_long2048/card.log`. Exit 4 = cards hotter than 50 C before loading (not a result; retry cooler).
If the 16 tokens differ from the recorded tail list, read the READ/chunk last_tok and values to tell a real fault from a near-tie rounding flip (the long kernels reproduce the decode index/attention sums; index q uses the prefill diag sum order).
