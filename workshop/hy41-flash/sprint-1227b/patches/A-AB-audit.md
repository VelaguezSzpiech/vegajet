# Independent sparse launch audit: direct4 plus B-query

No device. No deep scan, no A-03 raw cap, no merge optimization. Exact merged tree `05b23d057c714bce8c5f3d1071da230986a46343` from `git merge-tree --write-tree c4e4bdb3 e82c1e99`. Only the changed headers and engine TU were overlaid for a new build in the A bulk folder; dependency file confirms all five changed headers came from that tree. Reused read-only prompt/loader, all 196 modules checked against D's merge1 manifest, same gate table. Used an independently instrumented `tests/hy41_replay_kfd.cpp` stand-in, not the live engine. No KFD or GPU.

## Result

Q5 cache, context 1,048,576, way 26, JUNK=1, EARLY_CHECK and PATCH_CHECK. **PASS** 60 cases, 1,553,715 launches, 6,834,987 generic address arguments, 0 outside all allocations. Zero uploads out of range. 3,928,332 ranges in the prefill junk checker. Because its decode rules are incomplete, added a per-packet audit (`spa/work/ab-bounds.inc`): validate the grid, byte size and full extent of every far launch on each actual allocation, including peer inbox ownership. Recompute the mirror and stripe partitions from the store position, check every query scratch pointer against that row's scan and its sync reset, check merge inputs, tags and selected-list addresses through Q5 gather. Compare the peer send and receive addresses, tags and positions after all submissions, in sequence, independently for all six directions.

Typed far checks on three cards: **288,576 spans and 16,128 sender/receiver matches, zero errors**. Each card ran 492 direct launches, 1800 stripe scans, 1464 fused queries and 2688 Q5 gather rows. All three cards had the same 75 distinct (position,width) shapes. Cases at 2047, 2048, 2049; all widths 1..4 at 36860, 36864, 36865, 36867, 36868, 36872, 65536, 190463, 190464, 200000, 262144, 524288, 980144 and 1048568. Last valid position 1048575 width 1. At 36865 width 3 still uses direct; width 4 requires original scan (newest own=9217), correctly on all cards. The final allocation end includes position 1048575, not a token at index 1048576.

Separate C++ integer audit on that same overlay: PASS all 4,186,106 legal far start/width combinations, 139,274 direct, 4,046,832 stripe. Peak local scan 87381; 1536 largest rounded share vs 4608 LDS slots, 119126 allocated key tiles, 420704256 Q5 bytes per packed layer/card. These are bounds, not evidence that the hardware computed deep tokens correctly. `sw-at-` intentionally does not populate the distant prefix. JUNK tracks use-before-write on prompt buffers, not individual historical key values read in decode.

## Extra M2 check

D's actual `ae8843a5` M2 engine and paired prompt objects relinked against the same A-instrumented stand-in with M2 bounds and both legal prompt pack grids. Q5 1M way 31/128, **73 cases PASS**. 1,872,846 launches; 8,148,879 generic address arguments; 313,956 typed sparse extent checks; 17,352 sender/receiver matches, zero out-of-bounds or upload failures. JUNK PASS (4,798,290 ranges). Includes 2047, all widths at 2048 and 2049, direct/stripe cutoff and mirror transitions, width 4 at 1048571, width 3 at 1048572, width 2 at 1048573 and width 1 at 1048574 and 1048575. No claims about optional B-both or A-merges. `spa/work/m2-link.sh` reuses M2 objects read-only, `SLIDE_K=127 bash ../work/m2-run.sh recheck` for a new run, `python3 -B ../work/ab-report.py ab/slide127.log m2/m2full.log` checks both preserved results.

## Diagnostic alerts (both reported immediately in LEDGER.tsv)

- Initial audit stopped at a 16-group prompt `far_pack`. Same symbol has a separate launch contract in `core/hy41_prefill_bounds.hpp`: prompt 64 rows = 16 groups, decode = 2. Implemented the separate stage and packed allocation checks; no engine change.
- `SLIDE_K=66` run `second.log`: stock 8-byte heuristic interpreted five kinds of scalar pairs as addresses after exchange tags reached the VA band. Each offset is **card,tag**, two u32s, not an address: +56 on HcSiteKA/SiteKA/En3RowsKA and +112 on SplitPickKA. `ab-abi.cpp` verifies offsets. Typed coverage, junk and upload checks passed. Reran unchanged executable with legal `SLIDE_K=127`: same typed checks and case shapes, zero generic outliers. No address or kernel bug found.
- Same baseline `CHECK SIZE` notes for rmc_win_k2/3/4 as on production replay: 256 B explicit RmCoreKA, descriptor segment 512 including hidden arguments. Not a far query/scan argument mismatch. The typed audit checks each actual far argument size.

## Reproduction

Scripts are in `spa/work`; run from `spa/src` at `38c8bc01`. Raw logs and objects under `/srv/dev-bulk/builds/hy41/s1227b/spa/ab/` only. Existing log `slide127.log` is preserved, use a fresh name. The prepare scripts create fresh outputs, not intended to overwrite a populated directory.

```
# Clean directory only: bash ../work/ab-prepare.sh && bash ../work/ab-link.sh
SLIDE_K=127 bash ../work/ab-run.sh recheck
python3 -B ../work/ab-report.py ab/recheck.log
O=/srv/dev-bulk/builds/hy41/s1227b/spa/ab; export TMPDIR=$O/tmp
../../heavy.sh clang++ -std=c++20 -O2 -I$O/inc -I. -Iinclude ../work/ab-every.cpp -o $O/check_every && $O/check_every
../../light.sh clang++ -std=c++20 -O1 -I$O/inc -I. -Iinclude ../work/ab-abi.cpp -o $O/check_abi && $O/check_abi
```
