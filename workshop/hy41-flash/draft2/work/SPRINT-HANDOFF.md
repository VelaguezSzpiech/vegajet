# Drafted decode sprint, 12-26: handoff (stopped about 21:50 by the coordinator: owner wants DeepSeek workers)

## Where it is
- Worktree `/srv/dev-bulk/builds/hy41/draft2/w7`, branch `hy41/draft2-policy`, commit `dab0f42b` (on top of 1e9e7784). **NOT compiled, NOT tested.**
- Test text `draft2/work/edits.i32` = copy of `ffn/work/copy/copyedit.i32` (460 tokens, copy-edit of a document in the prompt).
- Accounting scripts `draft2/work/policy1/` (run from that folder: `python3 -I -c "import sys;sys.path.insert(0,'.');exec(open('run3.py').read())"`).
- No eng33 build, no card run, no background process of mine. `draft2/eng32` was made by someone else (21:41): do not use that name.

## Commit dab0f42b
Arm form `@confA-B-C` (percent, needs @spec): draft m is offered while the product of the first m confidences is >= value m. Without it `--spec-conf` as before.
- `tools/hy41_engine.cpp:179` parse, `:234` check, `ArmState.conf[3]`.
- `tools/hy41_engine_rows.inc:408-416`: the cards' skip limit is the smallest of the three; the row count uses the three values.

## Results (all DERIVED on the CPU, nothing measured)
1. The 0 ms suffix matcher asked for ALREADY EXISTS and is in the release arm: `@copy` (`core/hy41_copy_draft.hpp`, kCopyMin 5; call `hy41_engine_rows.inc:404`), off unless the arm names it. Nothing to build.
   Other minimum lengths do not pay: 3 = -5 % on code, 4 = -1 %, 6 to 8 = same as 5. "Return to source" variants: no gain (`copytext/replay.txt`).
2. Draft-count policy does NOT pay. Simulator of the host loop (`sim.py`, data `draft2/ev/base7_*.npz`) gives code 220.0 tok/s / 96 rounds and en 194.7 / 107 against the card's 217.8 / 97 and 194.8 / 107.
   Geometric mean over code, en, tool, de: today 0.80 = 195.8; best per-slot thresholds (0.8, 0.8, 0.5) = 195.9; flat 0.6 = 192.5 (code +3.7 %, others down);
   cost-aware choice with C(k) = 186 to 193; recalibrated confidences and copy-agreement as a feature = at most 193. KEEP 0.80.
   Perfect acceptance knowledge would give about +15 % (code 252, en 224, tool 234, de 182): only a better predictor or draft model reaches that.
   Data limits: tool uses `draft/work/cards/loop3.log`, de uses `loop2.log` (older draft step, its slots 2 and 3 look weak), so de is the least reliable.
3. Edits: with at most 4 rows the ceiling is 4 tokens per about 11.97 ms = 334 tok/s. Forecast for edits.i32 on the release build about 297 to 312 tok/s (last measured 223 on 12-25, older build).
   So the 400..500+ goal on edits is out of reach at 4 rows. With 6 / 8 rows (assumed +1.27 ms a row, rows 5..8 never measured): 344 / 369 tok/s on this text.
   More rows needs: kSiteRowsMax = 4 (`core/hy41_ffn_abi.hpp:64`), kSpecRows (`core/hy41_row_steps.hpp:16`), row kernels for 5..8 (rows_kN, gu_s64_rows, down tiles, site4_rows, out, ffn_out, head),
   row buffers and result slots, a check of launches per submit against the queue limit 1984 (1110 at k = 4 in an older form). Not worth starting inside this sprint.
4. Expert budgeting on draft rows: row m's argmax IS the committed token at position pos+m, so fewer experts on rows 1..3 changes committed text. Not exact; only as a quality-gated Turbo lever, not here.

## Next steps (if the card run is still wanted: it confirms edits speed; the policy part should confirm "no gain")
1. Build: copy `draft2/eng31/{cmake,mod,k-*.txt,one-base.txt}` to a new `draft2/eng33`; compile like `draft2/work/build31.sh` with `cd $B/w7`, through `../../heavy.sh`. Stand-in like `climb9-stand.sh` with w7.
2. CPU replay like `climb9-replay.sh` (new O), arms $O8, ${O8}@conf60-60-60, ${O8}@conf80-80-50 (O8 from `climb9-vars.sh`), with the edits case; must end with address check PASS and rc=0.
3. Run script like `climb9-run.sh` (new O and engine sha256): same ENG, `--arm $O8,${O8}@conf60-60-60,${O8}@conf80-80-50`, add `--case edits:$R/draft2/work/edits.i32:300:`.
   15 texts, rest 4000: about 130 s with loading, `-t 180 -m exact -c 0,1,2`. Read `loop.py draft2` first (climb91 RESULT is entered).
   Pass: code/en/de/tool tokens and BITS hash equal `cards/texts2.log` entry 0; edits tokens equal `cards/few1.log` entry 0 (plain, 300 tokens); all arms equal each other.
   `climb9-verdict.py` requires equal rounds in all arms: it needs a changed copy, because these arms differ in rounds.
4. A policy is taken only if the geometric mean over the texts rises by more than 0.5 %; expected: it does not.

## Traps
- In `climb91.log` the pattern `case code: N tokens in` also matches the MEASURED SPEC line; match `tokens in, out`.
- `draft2/work/copyedit.i32` (309 tokens, rewritten 12-26 21:39) is NOT the text of the old copy runs; use `edits.i32`.
- `spec_conf` 0 is forced when row 3 is older than 500 passes (`hy41_engine_rows.inc`); keep that with per-slot values (done).
- Another worker changes routing/weights in the same engine; this commit touches only arm parsing and the row-count choice.
