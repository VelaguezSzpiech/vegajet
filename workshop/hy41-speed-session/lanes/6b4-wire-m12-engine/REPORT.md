# Phase 6B-4 — wide private verification in hy41_engine

**CPU gates PASS.** Base `4d87c14ee37861d7c72f048e568c2f3052044f7e`. Patch `6b4-wire-m12-engine.patch` (SHA-256 `3271378f000dc7b88d40143c9415718bf89a6174361e8e6abb1951b63174fb63`), 15 paths including the new planner and integration test. The report, scripts, object files and logs are lane-local. The linked engine was **not run**. No device or GPU queue access. No hardware throughput, token parity, on-device synchronization or actual post-load memory claim.

## Controls and implementation

- Use `HY41_WIDE_ROWS=8 HY41_WIDE_SPEC=1` or `HY41_WIDE_ROWS=12 HY41_WIDE_SPEC=1` on the checked replicated private Q8-capable `@downrt`/`@rsplit`/Engram3 arm. Width alone opts in. `HY41_WIDE_SPEC=0` permits a control with the same allocation but legacy proposal policy. Absent or zero `HY41_WIDE_ROWS` leaves legacy admission and execution selected, even with `HY41_WIDE_SPEC=1`. Non-slot and striped modes do not opt in. Four physical homes and `--no-draft` remain suffix-only. One active home uses the existing scalar pass.
- `tools/hy41_engine.cpp`, `core/hy41_wide_step.hpp`: allocate M transient rows, still only C persistent caches. The widened scratch is shared with the old small-row RT path. The 1,536-byte RT completion array follows the original 192-byte prefix, preserving both the legacy fused list counter and exact arena alignment. GU scratch is cleared at layout transitions because the two counter/nibble layouts differ. Near delta via `RowAlloc` is 29,902,080 / 59,804,160 B, expert delta 1,711,616 / 4,206,336 B per rank for M=8 / 12. The existing far-minus-near counter includes scan growth. The existing 526,080 B adjustment, exact post-load comparison and 300 MiB floor remain enforced.
- `core/hy41_draft_engine.hpp` and engine: 12 hidden/region anchors and prepared-plan entries; target slots `[0,3072)` and draft slots `3072+64*c` in one 4096-byte pinned buffer. `core/hy41_uring.hpp` retains 256 entries normally and opens 1,024 for wide service (up to 768 reads). No wider peer BOs, KV replicas or draft copies.
- `tools/hy41/slots/stream.hpp` and `serve/`: propose once per multi-home lease with `WideSpecPlan`, suffix first. On an eligible miss, refill RoPE as needed and run one resident three-head DFly block on the last **committed transient row**. Set the device skip limit to zero so cumulative gating cannot suppress a later head before the planner's per-head confidence check. M=8 caps three active homes at 3+3+2 total rows, and four at 2+2+2+2. The planner still clips at the current pool, budget and context. The launch order is depth-major with a dense reversible permutation to the plan's slot-major order. `commit_wide` validates all ranks including cancelled and rejected tails before publishing prefix tokens; events and future anchors use launch indices. No rejected history is appended. Future private cache columns are masked and overwritten on replay; speculative depth never starts a new pool. `HY41WIDE` records epoch, active width, rows, offered, accepted, rejected, committed and proposal-through-fence milliseconds.
- `tools/hy41_engine_rows.inc` caches scalar lists by region, transient row, physical home and tile-local inbox row, separate from the legacy four-row merged keys. Each depth has distinct homes and a separate patched tag range. The four-row site, RM and far ABIs are unchanged. `wide::merge` retains complete tile sequences between expert products, including ordered store/pack, scan through merge, Engram send through consume and split first through pick. Singleton picks are converted too. At each of 41 MoE layers all picks precede one barrier-ordered M12 list, one GU and one down. Cross-rank submission and retirement before mailbox reuse is conservative: 167 internal fences for four depths, 125 for three. This also keeps queue windows bounded. Rarely used sync and mailbox rows are cleared at idle every 128 wide-mode passes. **Fence cost is unmeasured** and may be significant.
- M12 argument construction checks the scalar producer/consumer chain, formats, dense ID and weight strides, inputs and outputs. `SynthGuard::dispatch` checks the expected row count, layer and selected formats, grid and ABI, and allocation spans. Tile rows with reverse forms are checked byte-for-byte against the original scalar packets. The missing list symbol is in `ops/kernels/hsaco_gates.txt`; all nine consumers were already registered. The engine's existing module directory loader resolves base symbols outside the optional packed-code lists. Wide service checks for the pick and M12 symbols before accepting requests. Use a module set containing the M12 objects, independent attention and far kernels, and `split_pick2_rows` (the lane's `../../build/mod_p6cd` contains these).

## CPU evidence

`build/room.log`, `cpu/transcript.log`: 25 probes using the extracted real parser, loader metadata and `Prompt::plan`, terminating before the device declaration. The test checks the rank sums plus 526,080 B byte-for-byte, the exact next-boundary rejection, unset/zero equivalence, and invalid settings. Arena 32,266,780,672 B; floor 314,572,800 B. Q5, context inclusive of output.

| C | M | DFly | Max context | Free R0 B | Free R1 B | Free R2 B | +128 R0 B (reject) |
|--:|--:|:--:|--:|--:|--:|--:|--:|
|2|8|on|483200|314661632|381464064|412904960|313254656|
|3|12|on|298112|314981120|381783552|413224448|312870656|
|4|12|off|234496|316967424|383753472|405527808|314190336|
|2|4|on|491392|315855872|382658304|414099200|314467328|
|3|4|on|309120|315798528|382600960|414041856|313678848|
|4|4|off|242816|316030720|382816768|404591104|313216768|

- `build/libs.log`, `build/engine.log`: GCC 13.3 C++20 with `HY41_WITH_PROMPT`, rebuilt `engine.o`, `prompt.o`, `hsaco_gate.o` and runtime objects. `build/hy41_flash` linked cleanly, SHA-256 `71e4d4c353bb2638fbf19954735652cf804f902abb4b94549a62753ced709ac6`.
- `build/test.log`: ASan+UBSan `tests/test_hy41_wide_step.cpp` passed. Real 42-layer `StepBuilder`, arm patches, tag wrap, virtual weights/allocations, all three ranks and nine shapes spanning M=5…12 including both full M12 layouts. 27 ranked lists, 56,772 packets, 3,321 M12 dispatches. Checked reverse launches, grid/extent corruption, legacy M=4 two bases plus two depths of one home, 12 real draft anchors (3,672 checked launches), three-head fallback, suffix, lag inputs, cancellation, invalid late rank, partial rejection, rollback, stop and pipe lifecycle including four tokens at one fence.
- `build/regress.log`: separate sanitizer runs passed the 248,656-case wide planner, original synthetic guard, Phase 4 owner/cache/launch/stream and Phase 6A DFly suites. `build/cache_replay.log`: CPU fiber emulation of actual far store, pack and gather for two homes, Q5/Q8 and all 16 pairs of four-depth accepted-prefix lengths; 32/32 final cache comparisons against clean scalar replay passed.
- `build/gate.log`, `build/gate-mod.log`: CPU HSACO gates passed the supplied ten objects and the corresponding module set plus independent attention, independent far and tiled pick (13 objects, 26 kernels, no waivers or spills). No kernel source changed.
- `git diff --check`, byte comparison with the saved diff, reverse applicability and forward `git apply --cached --check --whitespace=error` against a temporary HEAD index passed.

## Reproduction from this lane

```sh
bash build.sh all
bash regress.sh
cmake --build build/cmake --target vj_hsaco_gate -j3
build/cmake/vj_hsaco_gate ../../build/mod_p6cd/{*m12*,*indep*,*split_pick2_rows*}.hsaco
clang++ -std=c++20 -O2 -ffp-contract=off -Wno-psabi -Wno-return-type -DHY41_EMU -Isource/tests/hy41_hip_emu -Isource cache_replay.cpp -pthread -o build/cache_replay
build/cache_replay
git -C source add -N core/hy41_wide_step.hpp tests/test_hy41_wide_step.cpp
git -C source diff > 6b4-wire-m12-engine.patch
```
