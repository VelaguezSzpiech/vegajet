# Lane 7D: wide DFly host wave (offline, base 9e5b17b)

`HY41_WIDE_DFLY_BATCH=1` opts in on the existing wide private service
(`HY41_WIDE_ROWS=8` or `12`, speculation and slot DFly enabled, Q8 draft
files provided). Unset/0 retains serial dispatch. `--no-draft` still wins.
C=4 normally omits the model; opting in there requires the model and a
context small enough for the full room check. No change to solo EngineDraft,
target row code, packed kernel selection or the promoted configuration.

Copy proposals run first. The owner resolves prior transient rows only for
misses. Near/end-of-context anchors get empty offers. For each of up to
four remaining slots, the service uses a private three-row workspace, not a
four-row draft (the fourth target row is the bonus). Startup checks the
real plans for each workspace, transient row and `pos % 4`: these determine
the entire far attention shape, including pool count. The three true-position
RoPE rows are generated with `EngineDraft::rope_rows` and copied in queue
order, so even positions 4096 apart cannot alias and need no refill fence.
Each layer's independent grids run side by side where the queue permits.
All exchanges are ordered; tickets and bank addresses advance in **dispatch**
order across slots. One completion per rank, all submitted before any wait.

## Memory

Slot zero reuses the solo workspace and idle timestamp buffer. Each additional
configured slot on **each rank**: scratch 4,194,304 + two embedding buffers
of 86,016 each + picked 256 + status 256 + RoPE window 1,536 = 4,368,384
bytes. Extra arena use vs a Q8-loaded host at C=2/3/4: 4,368,384 / 8,736,768 /
13,105,152 bytes. Relative to the default C=4 *target-only* configuration,
include the omitted model: 816,007,936 / 815,991,552 / 806,324,992 bytes on
ranks 0/1/2 respectively. This is consumption **inside** the unchanged
30.05 GiB private slab. C=4 also restores the ordinary 688,128-byte public
draft inbox per rank outside it; C=2/3 already have it. One 4 KiB pinned
host staging page. Result lines use the existing pinned page at 3072..3839;
no per-slot inbox or weight replication.
The private preflight still requires 200+100 MiB free on every rank and
checks actual against planned use. No device headroom was measured.

## Evidence and bounds

C++20 `-O2` synthetic TP3, site+duo+skip+wide screen, 12 anchor rows;
medians of five runs of `test_hy41_draft_batch bench` (500 iterations per
run). Serial `prepare`+`take`: 435.87 us/slot. Cached wave including rotary
generation and a no-device queue walk: 7.99 / 7.48 / 8.24 / 7.69 us/slot
for N=1..4. **Not GPU or end-to-end timings.** If the planning cost on the
serving CPU is the same, this removes about 0.86 ms at N=2 and 1.28 ms at
N=3, before any changes to queue overlap, fences or RoPE transfers. No
basis yet to claim 2.0–2.5 ms bind time.

This path still issues per-slot products. Rank 0's 102-launch draft plan
has 32 Q8 products (344,330,240 logical weight bytes) and one int8 screen
(124,185,600 bytes of tiles). These are not timing measurements. No ordered
per-kernel trace was available here. The current Q8 inner loop supports
1–4 vectors. Its three-vector and screen grids each use 6,144 B LDS; a
straight 9/12-vector expansion needs 18/24 KiB, beyond the requested 12 KiB.
No speculative fused kernel is shipped. Offline gfx906 `hipcc --genco`,
`llvm-readelf` and `llvm-objdump` on stock Q8 and the isolated `hs_rows3`
body: 30/24 VGPR for three-row Q8/screen, zero spills; one-vector Q8 uses
60 VGPR. ROCm 6.4.1 rejected the unrelated stock `hs_pick` aggregate store
at `vj_hy41_draft_hs.hip:169` (global address space); no module was replaced.

CPU checks: compile `tests/test_hy41_{wide_spec,draft_batch}.cpp` separately
with `-I. -std=c++20 -O2 -fsanitize=address,undefined`. The batch test checks
fresh solo vs cached kernel arguments on all ranks (allowing the expected
workspace, RoPE and ticket remaps), copy destinations, a single completion
wave, tag wrap, invalid anchors and injected rank faults. For a numerical
head check add `-DHY41_EMU` and link `tests/hy41_draft_{q8,skip,site}_emu.cpp`.
It compares three token and confidence bit patterns for a nonzero synthetic
64-token tile at N=1..4, **not** a full-model device parity run. For the
combined ASan/UBSan + EMU run compile the three emulator translation units
with `-O2 -fno-inline`: `Launch::entry` switches stacks instead of returning,
so inlined kernel locals can leave poisoned stack redzones for the next grid.
The test itself stays at `-O2`. The service translation unit requires
`-DHY41_WITH_PROMPT`.
