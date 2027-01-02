# Lane 2 — fused four-slot routing, M=2..12

**Offline implementation and CPU checks complete.** The current shared manifest binary rejects the new symbol; the staged, rebuilt manifest gate passes with no waiver. No GPU, simulator, queue, git, ledger, source-tree or shared gate changes. No hardware speed or device bit-parity claim.

## Staging and integration

Root: `/srv/dev-bulk/builds/m5n/fast/team/route`. Files mirror `/srv/dev/projects/m5n-fast` (P). Merge these changes into the corresponding P files, not over concurrent edits:

- `ops/kernels/m5n/vj_m5n_route.hip`: `M5N_DIRECT_GROUPED12=1` selects the new implementation. The existing `M5N_DIRECT_GROUPED=1` path is still available. Stock rf4/rf8 and old grouped-4 code objects compare byte-for-byte identical against P under the same compiler/flags.
- `tools/m5n/build_engine.sh:170` and `tools/m5n/vj_m5n_engine.cpp:335,590,2204`: opt in with **`M5N_ROUTE12=1` on the existing `M5N_PACKED=1` build**. Otherwise off. Emits `long20_route12.co` and compiles the corresponding host switch. Module `K("route12", "vj_m5n_direct_route")`; standalone flags `-DM5N_GROUP=4 -DM5N_DIRECT_ONLY -DM5N_DIRECT_GROUPED12=1 -DM5N_ROUTE_WAVES=12` on the usual packed gfx906 flags. The staged `long20_route12.co` is a copy of `fused.co`.
- Only the packed TEN lane-step MoE pick/group pair at M=2..12 changes. Dispatch once at the old pick position, same false barrier, **grid one workgroup, block `64 * max(8,M)`**, no dynamic LDS. Pass `{RouterArgs{lg,bias,ids,rw,3.16f,items,tokref,nitems},uint32_t M}` (72 bytes including tail padding). Do not pass the original pick's null output pointers. Skip that row batch's group dispatch. No change to recurrence, up/down, wider M, M=1 or other routing paths. Recurrence, when present, now waits for the entire fused packet; the standalone benchmark cannot quantify that overlap tradeoff.
- `tools/m5n/compact_abi.txt`: add `vj_m5n_direct_route=72`. `ops/kernels/hsaco_gates.txt`: add `vj_m5n_direct_route stream` (48 hard, no waiver). **Regenerate the gate table and rebuild `vj_hsaco_gate` from the merged manifest before using the shared full gate.**
- Test/probe sources: `tests/m5n_route12/{cpu.cpp,check.hpp,check_routes.py,probe.hip,offline.sh}`. From staging root: `bash tests/m5n_route12/offline.sh`. Needs read-only P and B plus the existing TheRock compiler. Produces a standalone linked host, not a populated engine distribution.

## Implementation

Each live wave performs the existing 512-expert sort, ballot and ordered ten picks. Only the new specialization replaces divergent queue shifts with lane selects. The first eight waves also initialize and scan 512 expert records. Distinct top-10 IDs per row allow one LDS OR per edge into a 12-bit mask. Popcount gives count and lower-row rank. The six DPP operations scan `(count << 24) | (ceil(count/4) << 16)` in each wave. Both totals are at most 120, so addition cannot carry between fields. Store the local exclusive prefix with the mask. A padded eight-word window sums preceding waves for each selected edge; virtual expert 512 reads all eight totals for `nitems`. Three workgroup barriers, no global atomics or intermediate global ID reread.

Records are ordered by expert, then ascending token row within each expert. Rank 0/4/8 writes a group header and `pad[0]`; each occurrence writes one distinct byte at tok offsets 0,1,4,5 and its compact `tokref`. Stock group uses atomic arrival order within experts: IDs, weights, item counts, expert/ntok, group base offsets and logical gather must match; raw token-slot order and corresponding references need not match that nondeterministic permutation. Unused bytes remain unspecified.

## Evidence

- `offline.log`, `cpu.log`: P's CPU fiber shim compiled the actual stock and fused HIP bodies with host ballot/readlane/DPP operations. Passed `B/low/captured.bin` M=3 and all M=2..12 on real logits, exact ties (up to 12 occurrences/expert), disjoint boundary-spanning IDs and seeded cases. IDs and weights compared bytewise, also checked against an independent sorted scalar oracle; group headers, offsets, bijection, decoded token bytes and output guards checked. CPU math is not device math.
- `routes.log`: all 4,095 nonempty masks and **2,310,840** real prefix edges across eligible widths and expert layers from `B/../release/work/ten100.xSt4H2/route.bin`. Counts include overlapping prefixes; M=12 yielded 81,007 groups / 211,680 edges.
- `strict.log`: P strict standalone mode with `B/gates/bin` ISA scanner, source scan and staged ABI. Final fused gfx906: **37 VGPR, 34 SGPR, 2,112 B LDS, 0 scratch/spills, 736 static instructions, 4,016 B text**, zero FLAT/MUL32/BFE64/LDS-direct. Old grouped-4: 44 VGPR, 4,256 B LDS, 788 static instructions. Static differences are not timings.
- `shared-strict.log`: full `B/gates/bin` fails only because the binary's embedded manifest lacks `vj_m5n_direct_route`. `manifest.log` and `staged-hsaco.log`: full strict and manifest PASS using the unchanged P gate sources rebuilt locally with the staged manifest and shared ISA scanner. No shared binary modified.
- `engine-host` linked with packed TEN + route12; shell syntax checked. `SHA256SUMS` records staged sources and primary artifacts. No full model launch or release build.

## Ready for owner-run verification

- Simulator payload only, when permitted: `./route-probe ../../low/captured.bin 3`, `./route-probe real12.bin 12`, `./route-probe ties12.bin 12`. Requires simulator-provided `FAKEKFD_FD`. `real12.bin` is the bias and first 12 rows of the first sufficiently wide capture. `ties12.bin` is the all-zero stress case. Both support any M=2..12.
- Authorized hardware benchmark payload: `./route-cold real12.bin 12` (repeat M=2..12). Requires `VJ_ALLOW_GPU=1` in an authorized hardware environment, refuses simulator mode. Four warm-up pairs then 41 alternating AB/BA pairs. Each arm poisons the outputs, performs a separate 64 MiB RMW eviction sweep outside the timed interval, then HIP events time stock pick+group versus the one fused dispatch. Checks outputs after every pair, prints raw microseconds and paired stock-minus-fused percentiles. Eviction is a cold-L2 proxy, not a cache-counter measurement. Neither executable was run here.
