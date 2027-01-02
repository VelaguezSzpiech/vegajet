# Wide DFly host wave

## Lane 8C: paired GPU products (offline)

* `HY41_WIDE_MAX_K=1|2|3` (default 3) is read when a wide owner opens.
  It caps both suffix-copy and confidence-filtered DFly proposals, before
  commit. With `HY41_WIDE_ROWS=12` and C=3, the ceilings are 6/9/12 rows.
  Existing budget, pool, context and width restrictions still apply. The
  drafter still computes its trained three rows, not a different model.
* `wide::PlanCache` now holds 64 layouts per card (`tools/hy41_engine_rows.inc:23`).
  No extra device buffers. Do not budget just 1 MiB host memory: on this
  build `sizeof(PlanCache)` is 18,448 B but a `RowLaunch` is 304 B. For
  example, 48 more populated layouts of 818 packets cost about 11.4 MiB
  per card for the packets alone, before capacity slack and patch vectors.
* Add `vj_hy41_draft_batch.hsaco` to the engine module directory and set
  `HY41_WIDE_DFLY_BATCH=1 HY41_WIDE_DFLY_FUSED=1` on a Q8 + screened arm.
  Disabled by default. Missing kernels are rejected at startup. `--no-draft`
  still wins. The batch validates every translated x/y address, shape and
  weight against checked solo plans for all anchors and residues at open.
  No new staging, scratch or peer traffic; one grid per product with the
  original group barrier. Singletons, one-vector products, gated correction,
  attention and exchanges use their previous kernels and ticket order.

The candidates below are ranked by logical weight footprint, **not** by
measured runtime. Rank 0, one three-row proposal, `core/hy41_draft_program.hpp:117-137`:

| Original kernel | Calls | Weight layout bytes |
|---|---:|---:|
| `draft_q8w8_3v3072` | 15 | 222,474,240 |
| `draft_hs_rows3` | 1 | 124,185,600 |
| `draft_q8w8_3v2816` (2560 on rank 2) | 5 | 45,957,120 |
| `draft_q8w8_3v1024` | 5 | 15,319,040 |

Q8 counts use 4,352 bytes per 64x64 record; the head counts complete
196,608+512 byte tiles including the error bounds used by the next stage.
The paired kernels cover all 26 sites. A lane streams a row directly into
VGPRs, converts each signed byte once for six scalar-activation FMAs and
preserves each solo accumulator's order. LDS only holds two sets of eight
wave partials. N=2 reads one tile; N=3/4 issue two adjacent groups for the
same tile, with a three-vector tail for N=3. This guarantees register reuse
within pairs, **not** L2 hits between groups. No silicon timings or HBM
counters; the proposed bind-time target is unverified.

Build from the source root, with `out` pointing to the lane build directory:

```sh
hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm \
  -std=c++20 -I. --no-gpu-bundle-output ops/kernels/vj_hy41_draft_batch.hip \
  -o "$out/vj_hy41_draft_batch.hsaco"
```

ROCm 6.4.1 metadata: Q8 35 VGPR / 100 SGPR, head 27 / 95; both 4,096 B
LDS, zero spills and private bytes. `vj_hsaco_gate`, `vj_isa_scan` and
`tools/hy41_hazard_check.py` pass. The sanitizer + HY41_EMU test below
also compares the actual new product bodies bitwise to solo on synthetic
multi-tile inputs for all four strides, and checks head tokens/confidence.
The full TP3 check is packet-level, not a full-model numerical run.

### AQL scope audit (8C source line numbers)

No `VJ_HY41_AGENT_FENCE` switch was added: the non-BAR0 dispatches are
**already AGENT/AGENT**. A switch could not remove a per-dispatch SYSTEM
fence here. Header scopes do not measure actual cache flushes.

* `core/hy41_uring.hpp:11-91` is host row I/O. Wide packets go through
  `tools/hy41_engine_rows.inc:525` → `tools/hy41_engine.cpp:707` (draft:
  `:1070`) → `Device::enqueue_kernel`, `core/kfd_runtime.cpp:3010`.
  The barrier bit is independent of scope. The defaults are both AGENT
  (`core/kfd_device.hpp:83-86,717,883`); this service does not override them.
* `core/kfd_runtime.cpp:3119,3146-3147` plus `core/kfd_aql.hpp:806-811`:
  first staged dispatch gets SYSTEM **acquire only** for noncoherent
  `VJ_VRAM_KERNARG=2` (see `core/kfd_runtime.cpp:1377-1390`). The completion
  BARRIER_AND is SYSTEM/SYSTEM (`:4011`). The strict-verify/raw-fast policies
  at `:3274,3353-3354,3419-3427` belong to prebaked replay, not this path.
  There is no `HY41_AQL_FENCE_MODE` reader here.
* BAR0 dispatches are **not** automatically SYSTEM/SYSTEM either. The relay
  uses tagged peer cells (`ops/kernels/vj_hy41_relay_m12.hiph:25,37-48`)
  with `glc slc` loads/stores (`vj_hy41_lines.hiph:46`, `vj_hy41_cells.hiph:26`).
  Making all BAR0 and packet-zero headers SYSTEM/SYSTEM would strengthen,
  not relax, current policy. No changes were made to exchange, publication
  or completion fences.

## Lane 7D baseline (offline, base 9e5b17b)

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
