# DS41 root-only verify — offline handoff

`lane.patch` applies to **20cec1186ee6a55a3275005ebd3a25e3218ff21b**. `git -C checked apply --check ../lane.patch` passed on a clean local clone matching `/srv/dev-bulk/vj-ds41-swarm/repo` HEAD. The shared working tree had an unresolved merge, including `core/ds41_dispatch_hot.cpp` and `cmake/hsaco_manifest.cmake`; this check is against the commit, not the uncommitted merge. No edits to that repo. Patch and object hashes: `SHA256SUMS`.

## Behavior

Use `VJ_DS41_DEPTH_GOV=1 VJ_DS41_VERIFY_M1_K0=1` with a promoted DS41 batched verify plan (e.g. `VEGAJET_DS41_VERIFY=6`); leave `VJ_DS41_DEPTH_GOV_RAW_STEP` unset. Flag off retains the old M=2 guess path. No new scalar lowering, RawReplay, or changes to prompt chunking.

- `depth_gov_zero_step` sends only the root through a scoped `step_batch` mode. One prediction, no draft, no accepted guess or speculative-token charge. Uses the last context slot. The existing verify commit handles KV, Engram, DSpark window and hidden tap. A missing batch or invalid prediction fails instead of scalar replay. No scalar shadow replay or speculative pruning for this one row.
- `prefill_chunk` retains the verify host/template, attention, micro, index and compact seed paths. Index strides use metadata from the next allocated arena slot; no second token is populated or submitted. Some existing kernels still have fixed-capacity tiles and inactive lanes. This is **one logical row**, not a guarantee of half the instructions.
- Dense SOL v5 instantiates `run<1,F>` for the three formats with verify's DOT/FMA and 4/2/1 reduction. The singleton macro router calls the same `macro_route` with one token. PMC GU uses the live 168-WG grid, DOWN keeps slot order and combine7. Width eligibility also covers V5 AR, WoA, head and router. The governor measures M=1 separately from M=2.
- No DSpark submission in the root step or a zero-pinned cycle. A governor **probe** that decides k=0 after reading neural confidence has already paid for its proposal; that earlier work is not eliminated.

## Evidence

- `bash cpu.sh` → `host2.log`, exit 0. Direct clang++ CPU build of changed engine/dispatch/governor sources and synthetic TP3 test, linking pre-existing offline W87 CPU archives for dependencies. **32/32 IDs** and every tested FP32 body byte identical for M=1 vs M=2 and M=6 row 0. Exactly one head/rank, no proposal/scalar, inactive row untouched. Mixed schedule 14/14 tokens with KV/history/window checks; corrupting the scalar path distinguishes the legacy fallback.
- `bash oracles.sh` → `oracles-final.log`, exit 0. Standalone `test_ds41_verify_lean_m2_cpu.cpp` with `-DVJ_M1_ORACLE_ONLY` replays v5 dense stage/product for W4A4, Q8 and W4A8 and checks GU codes, scales, sums, DOWN partials and combine7 against M=2/6 including negative controls. V3 CPU router BF16/FP32 row-zero checks, 672 V5 AR replays, 2716 governor/cascade checks passed.
- `bash compile.sh` → `gates2.log`, exit 0. Direct TheRock hipcc `--genco --offload-arch=gfx906` plus unbundle. All **9 delivered objects / 19 kernels** passed the repository `vj_strict_gate.py --max-vgpr 40` (including ABI maps where needed). `python3 audit.py` → `manual.log`: max 40 VGPR, 11,264 B LDS, 13,608 B whole-object `.text`, no spills, scratch, FLAT or BFE64, by-value argument at offset zero. The initial multi-entry macro-router object exceeded the whole-object text limit despite per-symbol passes; it was discarded in favor of the separate M=1 entry. `privacy-final.log`: PASS.
- `hsaco/` is a tested subset, **not** a complete install. Rebuild dependent existing objects from patched source before deployment; stale width guards can reject M=1. In particular refresh GU prep, onepass router and AR variants when used. No CMake build or GPU invocation here.

## What is not proved

The CPU checks establish bit equality for the cases above, not the end-to-end model SHA on MI50. Full-plan numerical parity, optional fusion combinations, and wall time remain unverified. For live validation compare root IDs, logits and committed state at identical prefixes against M=2/6, including ring wraps and 128/512 boundaries; use identical prefill and isolated prefix-cache state per the W87 report. Measure pinned k=0 separately from probes. **10–11 ms = 90.91–100 tok/s**, not a 106.71 tok/s floor; the latter needs at most 9.3712 ms per committed token including overhead.
