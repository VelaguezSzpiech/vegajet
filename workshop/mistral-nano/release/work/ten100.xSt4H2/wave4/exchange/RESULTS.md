# Lane 2: exchange timeline and wire bytes

**Status: written and reviewed by reading only. Nothing here was compiled or run**: the session had no shell. VGPRs, spills,
text size, vector MUL32 and the CPU test are all open. Run `./run.sh` (CPU test, then `hipcc --genco`), then the strict gate.
`/etc/workstation/STORAGE.md` and the `vegajet` skill were not readable either (permission).

## Proposal: two-owner exchange, x8 link carries 1 payload instead of 2

Today every rank sends its partial to both peers. Instead ranks 0 and 2 each own half of the cells, add the three partials
and send the sum back; rank 1 (x8) owns none. The prefill path already does this (`vj_m5n_ar_rsag_f16`, `slow_rank`), the
verify path does not. Cells stay 8-byte {3 x fp16, tag16}; no 16-byte cells, no new flags, same 30 x 1024 groups at M30.

M30, one exchange, P = 30 x 1024 x 8 = 245,760 B. Times are P over the raw link rate (7.88 / 15.75 GB/s), so lower bounds.

| | sent = received now | new | link time now | new |
|---|---|---|---|---|
| rank 1, x8 | 2 P | 1 P | 62.4 us | 31.2 us |
| ranks 0 and 2, x16 | 2 P | 1.5 P | 31.2 us | 23.4 us |
| all ranks, sent | 6 P | 4 P | | |

`ar_mix_fast_m` runs 44 times a step (32 X2, 12 X1 of blocks without experts), about 101 / 105 / 109 us each with your means.
Ceiling: 44 x 31.2 us = **1.37 ms a step**, only if the x8 link is the limit throughout. The second hop costs something
that only a GPU run can show. `compact_down` (28 launches) could follow; its exchange runs beside the experts' product, so
its gain is unknown.

- **Rank consistency:** all ranks, the owner included, unpack the same 8 bytes.
- **Numerics change:** the sum is rounded once more to fp16. Output is not bit-identical to the current kernel, so it needs
  the quality/token gate, not only a parity check.
- **Two banks are still enough:** a rank finishes launch n-1 only after both others (owner) or the owner (non-owner) entered
  n-1, hence finished reading n-2. That covers every cell it overwrites in launch n.
- **Fails closed:** 2 s limit, 50 us once lost, as `ar_cells`. New: a sum outside fp16 or NaN sets `status`; the engine then
  reports it as "all-reduce timed out". Cells switched off (`kNoTag`) also set `status`.
- **Shared cells:** `compact_down` and `ar_mix_fast` use the same layout counter (`mix_layout(M)`). Mixing the old
  `compact_down` with the new X2 is safe: the old one rewrites all cells, the new one reads only cells it writes.

To try it: put `vj_m5n_ar_mix_star.hsaco` beside the other objects, and in `ninth.cpp:641` change the object name only:
`k.ar_mix_fast = K("vj_m5n_ar_mix_star", "vj_m5n_ar_mix_fast_m");` (all ranks).
It combines with your fused push: the projection then stores its partial to the owner only, one store instead of two.

## Skew between adjacent labels

Yes, about half of it moves. Eleven consecutive `PART V 30` lines (2408-2448 of rgA.log), means in ms, added by hand:

| rank | ar_mix_fast_m/30 | compact_down/930 | sum |
|---|---|---|---|
| 0 | 4.453 | 4.805 | 9.258 |
| 1 | 4.728 | 4.734 | 9.462 |
| 2 | 4.929 | 4.558 | 9.487 |
| spread | 0.476 | -0.247 (0 to 2) | 0.229 |

Line 2356 shows it more strongly: X2 4.69 / 4.85 / 5.15, sums 9.02 / 9.01 / 9.13. The idle field is 0, so waiting for a peer
is counted inside the exchange label. Rank 2's higher X2 is therefore partly waiting, not slower work; judge changes by
step wall time or by the sum, never by one rank's X2.

## Fence scopes (`m5n_hsa.hpp:392-431`)

| packet | barrier | acquire | release |
|---|---|---|---|
| first of a submission | as given | SYSTEM | NONE |
| later, starts a stage | 1 | AGENT | NONE |
| later, sibling in a stage | 0 | NONE | NONE |
| closing BARRIER_AND | 1 | SYSTEM | SYSTEM |

`--ar-system` makes exchange packets SYSTEM/SYSTEM, `--fence-all` puts fences on every packet; both default off, keep them off.

- Keep: the first SYSTEM acquire (host-written arguments), the AGENT acquires (stale L1), the closing SYSTEM release.
- The exchange needs no release: cells are nontemporal stores and the receiver polls the data itself.
- Only candidate: the closing packet's *acquire* could be NONE, since no kernel follows it and the next submission acquires
  SYSTEM itself. At most one fence a step, not measured. Low priority.
- No fence on the X2 path is removable, so the gain has to come from bytes.

## Rejected

- Four 15-bit values + 4-bit tag per cell: 25 % fewer bytes against 50 % on x8, loses a mantissa bit and most of the tag.
- 16-byte cells: already regressed (pair40).

## Files

`star_core.h` (protocol, shared by kernel and test), `ar_mix_star.hip`, `test_star.cpp` (agreement, exact values, byte counts,
tag wrap, missing rank, fp16 overflow), `run.sh`.

Gate order: `run.sh`, strict gate (48 VGPR, 0 spills, 24,576 text, no vector MUL32), X2 microbench at M 10/20/30, then
M30 step wall time and the token/quality gate.
