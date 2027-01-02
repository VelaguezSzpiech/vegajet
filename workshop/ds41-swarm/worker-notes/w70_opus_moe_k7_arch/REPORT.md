# W70 — raw K7 MoE block (vj_ds41_raw_gu + vj_ds41_raw_down), offline architecture pass

Offline only: CPU, compilers, Python. No `/dev/kfd`, no `gpuq`, repo untouched. **No device timing exists for anything
below. Every speed number is either a cited live/Card-0 measurement or a labelled projection** (`model.py`).

## TL;DR

| | |
|---|---|
| Deliverable | `vj_ds41_raw_k7.hsaco` (drop-in: same 3 symbols, same AMDHSA kernarg layouts, same grids 168×512 / 180×512) |
| Gates | strict gate `--max-vgpr 40 --gate-bin-dir repo/build-gpu --abi-header`: PASS; 0 scratch, 0 spills, 0 FLAT, **0 MUL32**, 0 BFE64, 0 hazards, VGPR 40/40/40 |
| Parity | **Bit-identical** to the repo-source baseline in every dumped region (out, status, rx0–2, flag0–2, hc, partial) on a CPU gfx906 ISA emulator: 30/30 runs, full grids, all 3 kernels, 2 seeds × {full, inactive, abort} × 2 BAR0 variants. Both binaries also match an independent numpy reference EXACTLY (`emu/logs/compare_default.log`) |
| Other objects from the same `.hip` | `vj_ds41_k7_v3`, `vj_ds41_k7_v2`, `vj_ds41_k7_compute_bench`, `vj_ds41_k7_q2_moe`: **byte-identical** to repo builds (all changes are under `VJ_DS41_RAW_K7`) |
| Projection | **≈ −0.20 ms/tok** (default) and ≈ −0.25 ms/tok with the opt-in direct-push variant. **The 0.50–0.90 ms/tok target is not reachable by in-kernel changes**: at 100 % of the 715 GB/s empirical peak with zero ramp/epilogue cost the in-kernel ceiling is ≈ 0.62 ms/tok (Card-0 basis). See §1. |

## 1. Diagnosis — two premises of the brief do not hold

**(a) GU is not at 59 % of HBM2.** The 767 MB/tok figure is the **Q2** row stride (1600 B). The raw path runs **Q3**:
`q3_gu = dim/32·12 + dim/64·4 = 2240 B/row` (`core/vm_engine.cpp:8586`), `q3_dn = inter/32·14 = 336 B/row` (`:8589`).

| per card, per layer | bytes | floor @715 GB/s | live (HANDOFF MRI) | Card-0 |
|---|---:|---:|---:|---:|
| raw_gu (6×768×2×2240 + 768×2×2880) | **25.07 MB** (1003 MB/tok) | 35.1 µs | 45.5 µs = 551 GB/s (**77 %**) | ~40 µs = 627 GB/s (**88 %**) |
| raw_down (6×5120×336 + 5120×432) | **12.53 MB** (501 MB/tok) | 17.5 µs | 38.8 µs = 323 GB/s (45 %) | 28.1 µs = 446 GB/s (62 %) |

GU is already near the empirical ceiling on Card-0; its live gap (≈5.5 µs) is dispatch/fence overhead outside the
kernel. Down's live gap includes the overlapped 3-card BAR0 AllReduce wait (+9.8 µs/call, cross-card skew + PCIe).
In-kernel ceiling, both kernels at 715 GB/s with zero ramp/epilogue: (40−35.1)+(28.1−17.5) = 15.5 µs/layer = **0.62 ms/tok**.

**(b) LDS is not what limits raw_down occupancy.** A 512-thread WG is 8 waves. At 40 VGPR a SIMD holds 6 waves, i.e.
24 waves = **3 WGs per CU**, and the grid is exactly 180 WGs = 3 per CU. LDS 13,304 B would allow 4 WGs/CU (not "4 WGs
= 16 waves": it is 32 waves). Shrinking LDS to ≤10,880 B changes nothing; 6 WGs/CU would be 48 waves (> 40 hardware
slots). Occupancy can only change with a different grid/WG shape on the host side. (`model.py` prints the table.)

**Where the time actually goes (static ISA of the repo source, `base/new.s`; shipped binary similar):**

1. *HBM-idle prologues.* `stage_gu` waits `vmcnt(0)` after each of its 3 x loads (3 serialized L2 trips) before the
   barrier, and only then issues the first weight load. raw_down's prologue is **5 serialized L2 round trips**
   (ids/w, post, comb, Q8 codes, scales — each `if (tid < N)` block ends in `vmcnt(0)`) before the barrier. All 1344 /
   1440 waves sit in this phase at kernel start, so HBM is idle for ≈2–3 µs per kernel.
2. *gfx906 barrier rule.* LLVM's `SIInsertWaitcnts` puts a full `s_waitcnt vmcnt(0)` before every `s_barrier` on
   targets without back-off barriers (gfx906, xnack). A weight prefetch cannot stay in flight across `__syncthreads()`
   — not even with an LDS-only fence (tried, `build/trials/g4`). It can only overlap the staging *before* the barrier.
3. *Dependent round trips.* raw_down: 3 dependent HBM trips per 16-row unit (stream B is loaded on demand each
   iteration); GU: 6 per wave (two rows × {2 stripes, 2 stripes, tail}).
4. *ALU is not the limiter.* Q3 GU loop: ~130–156 VALU per wave-iteration for ~3.6 KB of unique HBM bytes →
   VALU-bound limit ≈ 2.6 TB/s/GPU, i.e. ~27 % VALU busy at HBM peak; down ≈ 33 %. Unpack cost is irrelevant.
5. *Work balance.* GU: 168 WGs ≤ 180 resident slots, all co-resident; shared-expert WGs move 1.29× the bytes of
   routed ones (tail of ~1 MB with 24 WGs active). Down: 14 units over 8 waves (2,2,2,2,2,2,1,1) — inherent to
   14/8, rebalancing into smaller units does not lower the per-wave maximum.
6. *MUL32.* The repo source compiles to 2 × `v_mul_lo_u32` per kernel (`(row+local)*stride`); the shipped binary
   has 0 (W59 "compact", whose source was never merged — see §5).

## 2. Redesign (what changed — numerics untouched)

All per-row arithmetic is the original helper code (`consume`, `dot_q3_lo/hi`, `dot_q4_bias_lo/hi`, `accum_dot`,
`sum32`, `sum8`, `k7_swiglu`, `k7_combine7`, FP16 wire, `k7_wire_reduce3`, `k7_hc_post_elem`) with the same logical
lane → block order (GU: lane l accumulates l, l+32, …, l+128; down: k, k+8, k+16), so results are bitwise equal by
construction; the emulator check (§3) runs the actual binaries.

**raw_gu (`src/vj_ds41_raw_k7.hiph: gu_raw`)**
- Prologue: all three x loads **and stripe 0 of the wave's first row (2 code x4 + 2 scales)** are issued together
  (an empty asm launders x0 so the scheduler cannot hoist the quantization above the weight issue). The barrier then
  drains an HBM trip that overlapped the staging instead of following it: one L2 trip + one HBM trip in parallel
  instead of 3 L2 + 1 HBM in series.
- The half-wave's two rows are one 10-stripe stream in 5 groups (row 0 stripe 4 shares a group with row 1 stripe 0):
  5 dependent HBM trips per wave instead of 6, `vmcnt(4)` between the two halves of a group.
- Row offset via `v_mul_u32_u24` (inline asm helper as in `vj_ds41_verify_gu_compact.hip`), LDS view with a uniform
  per-stripe base → **0 MUL32**. 40 VGPR, 7,648 B text, LDS 7,808 B (unchanged).

**raw_down (`src/vj_ds41_raw_k7_down.hiph: down_raw`)**
- Prologue: ids, weights, post, comb, Q8 codes, scales and sums issued in one batch → **1 L2 trip instead of 5**.
- Unit (16 rows × 1 slot): blocks k and k+8 of both rows (4 code x4 + 4 scales) issued together, block k+16 issued
  as soon as block k is consumed → **2 dependent HBM trips instead of 3**, waits `vmcnt(4) / vmcnt(4) / vmcnt(0)`.
  Loads are unconditional (row pair clamped into the tile, block clamped below nblk; clamped lanes do not consume)
  so the waits do not merge pessimistically across divergent branches.
- An opaque lane index keeps per-lane address arithmetic inside the ≤2-trip unit loop: without it machine LICM
  hoists a dozen loop-invariant offsets and the kernel spills 59–191 VGPRs (the q2 build needs
  `-mllvm -disable-machine-licm` for the same reason; build flags are not ours to change).
- Epilogue: the last-arrival WG fetches its HC residual rows **before** `publish_and_wait` (they do not depend on
  the AllReduce; `fo` and `hc` are distinct operands of the fused HcPost pair, `vm_engine.cpp:8684`), so only the
  rx read remains after the peer flags. BAR0 protocol (R1–R4, last arrival pushes and publishes) unchanged.
- 40 VGPR, 0 MUL32, LDS 13,304 B (unchanged; not a limiter, §1b).

**Opt-in `vj_ds41_raw_k7.direct_push.hsaco` (`-DW70_DIRECT_PUSH=1`) — BAR0 latency hiding.** Each tile third pushes
its own 32 rows straight from registers right after its combine, drains, `__threadfence_system()`, then arrives on
the counter; the last arrival only publishes. Removes the partial store→drain→reload trip from each tile's critical
path (≈ −1.2 µs/call projected). Tiles were already published independently as they finish (other tiles keep
computing), so "push as soon as ready" at tile granularity was already true; this goes to third granularity. It
changes the cross-WG ordering argument for the flag (still the same hardware property R1 relies on within a WG, plus
a system-scope release per third), so it needs a live 3-card parity + timing A/B before any promotion. Same parity
and gate results otherwise.

## 3. Verification

Tool: `emu/` — a wave64 gfx906 interpreter that runs the **compiled code objects** (ELF + kernel descriptor +
AMDHSA initial state) at full grid size with synthetic weights and the exact `K7GuFusedArgs` / `K7DownArgs` layouts.
Exact-rounded FMA (self-tested against `Fraction`), IEEE RNE f32/f16, DPP/swizzle, in-order `vmcnt`/`lgkmcnt`.
Loads write their registers only when a wait retires them, and touching a pending register raises `Hazard`, so a
missing `s_waitcnt` in the candidate is caught (negative control in `emu/tests/`). Details and limits: `emu/README.md`.

| object | vs repo-source baseline (`base/raw_k7.hsaco`) | vs independent reference `ref_k7.py` |
|---|---|---|
| baseline, repo source rebuild | — | ALL EXACT (`logs/ref_validate_repo_rebuild.log`) |
| shipped `09ec061f…` | — | ALL EXACT (`logs/ref_validate_shipped.log`) |
| **`vj_ds41_raw_k7.hsaco` (deliverable)** | **ALL IDENTICAL, 30/30** (`logs/compare_default.log`) | ALL EXACT |
| `vj_ds41_raw_k7.direct_push.hsaco` | gu, compute identical. down: out, status, rx0–2, flag0–2, hc, counters identical; **only the private tile image `partial+256` differs** (not written: this variant pushes from registers) | EXACT except that region |

Matrix: 2 seeds × {full: 6 valid experts; inactive: idx[2]=−1, w[4]=0; abort: idx[3] ≥ experts → zero slot +
sticky status} × {(me=seed%3, epoch odd/even, hc on), (me=seed+1, other parity, hc off)}. Inputs include an
all-zero Q8 block and an outlier block. The direct-push `partial` difference is expected and harmless: the engine
allocates that buffer per layer as private raw-down scratch (`vm_engine.cpp:8717-8723`, "Private per-layer arrivals
followed by a local FP32 tile image. No peer aliases"). Only the 64 arrival counters are host-visible, and they
return to zero in both binaries.

Emulator controls: the shipped and repo-rebuild baselines are also bit-identical to each other, even though their code differs. A mutant that only swaps the slot-combine operand order is caught (260 bytes differ, up to 512 ULP), and a load consumed without `s_waitcnt` raises `Hazard`. The emulator covers 163 opcodes, the union over all four binaries (`emu/logs/opcodes_exercised.txt`).

What this does **not** cover: real cross-CU and PCIe concurrency (the emulator runs workgroups sequentially), and
hardware `v_rcp_f32`/`v_exp_f32` ULP behaviour. Neither matters for the default object: it uses the same
rcp/exp instruction sequence and the same BAR0 protocol as the baseline. Both matter for direct-push, hence §7.

## 4. Fusing raw_gu + raw_down (question 3)

Not worth it, independent of register pressure:
- Every down tile needs **all** 7×768 GU activations → a grid-wide dependency. Inside one launch that is a cross-WG
  spin-wait; with 168–180 WGs that is the W44A dead end (consumers holding CU slots, BW halved), and it is only
  deadlock-free if every WG is co-resident, which nothing guarantees on a shared device.
- The only saving is one launch boundary: W59_MAIL measured −40 launches as neutral (2.2 µs/launch AQL gap ≈
  0.09 ms/tok upper bound).
- W58A's 52 B spill: one function holding both phases must allocate the union of both live sets — the GU LDS
  activation path (`consume` on LDS halves + 5-stripe stream state) and the down path (row-pair + 8-lane state),
  each instantiated for W4 *and* Q3, plus the values carried across the phase boundary (slot/expert/tile indices,
  descriptors). Splitting by WG role does not remove the grid barrier; it only moves the spill.
- Two kernels at 6 waves/SIMD with batched prologues (this deliverable) keep both phases at full occupancy.

## 5. Provenance note

The shipped `repo/build-gpu/hsaco/vj_ds41_raw_k7.hsaco` (`09ec061f…`) is the W59_K7 "compact" trial
(`w59_astra_k7/trials/compact.log` matches it exactly: VGPR 38/40/37, text 3464/5844/7028). Its source was overwritten
and never merged; a rebuild of the repo source gives `07b3866d…` (2 MUL32 per kernel, down x4 = 7). This work starts
from the repo source; both binaries are used as parity references.

## 6. Files

- `vj_ds41_raw_k7.hsaco` — deliverable (default). `vj_ds41_raw_k7.direct_push.hsaco` — opt-in variant.
- `src/vj_ds41_k7_v3.hip`, `src/vj_ds41_raw_k7.hiph`, `src/vj_ds41_raw_k7_down.hiph` (new) — drop into
  `repo/ops/kernels/`; `patch/w70_raw_k7.patch` is the same as a diff. `patch/w70_cmake_dep.patch` adds the new
  `.hiph` to the raw_k7 extra deps (`CMakeLists.txt:279`). The strict gate passes with the exact CMake invocation too
  (`--src vj_ds41_k7_moe.hip --src vj_ds41_k7_v3.hip`), for both objects.
- `build.sh` — compile + strict gate + audit with the manifest flags. `model.py` — byte/occupancy/projection
  arithmetic. `tools_loopstat.py` — hot-loop instruction mix. `emu/` — gfx906 ISA emulator + K7 harness (§3).
- `base/` — repo-source baseline build and disassembly; `build/other/` — the four other objects (identity check).
- `SHA256SUMS`.

## 7. What must happen on hardware before promotion

1. Card-0 `vj_bench_raw_k7` (compute entries) A/B vs shipped, rotating ≥4 weight images.
2. 3-card live 40L Raw: token-exact output sha vs golden, then timing of `vj_ds41_raw_gu` / `vj_ds41_raw_down`.
3. Only then the direct-push variant, with the same two steps.
