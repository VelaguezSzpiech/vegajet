# W76 — DS4.1 Flash 1214: clean-slate PMC GU/DOWN verify kernels (offline)

**Offline only:** CPU, compilers and Python only. No `/dev/kfd`, no GPU, no `gpuq`, no execution of
any HSACO, and `/srv/dev-bulk/vj-ds41-swarm/repo` was not modified (all work was staged under
`/srv/dev-bulk/vj-ds41-swarm/w76_pi_verify_moe_sub12ms_kernels`; the patch was only dry-run against the
checkout). No measured speedup, model-token parity, acceptance or live latency is claimed.

## Deliverables (all in this directory)

- `hsaco/` — four gfx906 code objects + three-column `SHA256SUMS` (`<sha256> <bytes> <name>`):

  | module | SHA-256 | bytes |
  |---|---|---:|
  | `vj_ds41_verify_pmc_gu4.hsaco` | `a9221c058d97299e271409e05b0f26f07c1a71a22d3ee9b4a06eead73fd0d975` | 14704 |
  | `vj_ds41_verify_pmc_gu6.hsaco` | `46c65538246357610d92d332a3163da9c16f03494be301e99b1721855cd597d1` | 16216 |
  | `vj_ds41_verify_pmc_down4.hsaco` | `64979bf8abdd1d8bdb58c241e60581cfc8b5b63c53173880a3cde489e6cfca1d` | 14912 |
  | `vj_ds41_verify_pmc_down6.hsaco` | `7319ddf576fdededbe46d97c71818cfe8f54eef5151fdb32afc0b7677452a9f3` | 14912 |

- `verify_moe_sub12ms.patch` — unified diff (9 files, 958 lines) against the pre-change working-tree
  snapshot; apply-tested on a reconstructed base tree with `patch -p1` plus byte comparison of all 9
  resulting files (`logs/patch_dry_run.log`). The repository working tree changed concurrently during
  this offline session (W74 candidate GU4/GU6/DOWN6 were installed in `build-gpu` at 19:32, and other
  workers edited `core/ds41_dispatch_hot.cpp` / `cmake/hsaco_manifest.cmake` / `hsaco_gates.txt`), so
  the patch base was reconstructed as git HEAD for the four untouched-by-others kernel/ABI files and
  current-working-tree-with-our-hunks-reverted for the three shared files; we did not modify the repo. It adds the two new `.hiph` implementation
  headers, switches the `VJ_VERIFY_PMC` paths of `vj_ds41_verify_gu_compact.hip` and
  `vj_ds41_verify_down_v5.hip`, adds `vj_verify_pmc_down4`, and wires the new object/grids in
  `vj_ds41_verify_pmc.{hpp,abi}`, `hsaco_gates.txt`, `cmake/hsaco_manifest.cmake` and
  `core/ds41_dispatch_hot.cpp`. Non-PMC builds are untouched (byte-identical control objects below).
- `tools/` — CPU parity harnesses (`gu_parity.cpp`, `gu_epi_parity.cpp`, `down_parity.cpp`) and
  `parity_test.cpp` draft; `logs/`, `analysis/`, `stage/` contain the gate, ELF metadata, ISA dumps
  and staged sources used to build/test everything.

### Toolchain and reproduction

TheRock 7.12 `hipcc` (clang 22), `--genco --offload-arch=gfx906 -O3 -fuse-cuid=none
-I stage -I repo -I repo/ops/kernels -I repo/include -DVJ_VERIFY_PMC -mllvm -disable-machine-licm
-DVJ_VERIFY_MAXM={4,6}` plus `clang-offload-bundler`; see `build_one.sh`. `down_v5.hip` defaults
`VJ_VERIFY_MAXM=6` when unset, so the existing `pmc_down6` CMake build is unchanged; the new
`pmc_down4` registration passes `-DVJ_VERIFY_MAXM=4`. Strict gate:
`tools/vj_strict_gate.py --max-vgpr 40 --max-lds 16384 --gate-bin-dir <gate> --kernarg-map
stage/ops/kernels/vj_ds41_verify_pmc.abi --src stage/ops/kernels hsaco/*.hsaco`; because the
in-tree `vj_hsaco_gate` embeds the old `hsaco_gates.txt`, the log `logs/final_gate_staged_manifest.log`
uses a rebuilt gate binary with the staged `hsaco_gates.txt` (`vj_verify_pmc_down4 stream`).
`--skip-manifest` / the existing gate binary otherwise pass the unchanged symbols
(`logs/final_gate_full.log`).

## 1. Existing verify MoE kernels and W74 candidates

The live PMC dispatch (`VJ_DS41_VERIFY_PMC_KILL=1`) selects:

| object | kernel symbol | source | explicit args / ELF seg | hidden X |
|---|---|---|---|---:|
| `vj_ds41_verify_pmc_gu4/6.hsaco` | `vj_verify_pmc_gu4/6` | `vj_ds41_verify_gu_compact.hip` (`VJ_VERIFY_PMC`, `VJ_VERIFY_MAXM=4/6`) | `GuArgs` 192 B / 448 B | 192 |
| `vj_ds41_verify_pmc_down6.hsaco` | `vj_verify_pmc_down6` | `vj_ds41_verify_down_v5.hip` (`VJ_VERIFY_PMC`) | `downv3::Args` 112 B / 368 B | 112 |

The `pmc_gu4/6` objects also use `vj_ds41_verify_gu_prep_m{4,6}_compact` from the non-PMC compact
objects for routing/CoPrune and activation packing. Weights of each unique active expert are read
**once** across all owning tokens in all inspected kernels: the incumbent `rows`/`single` paths
branch per owner but reuse `wg`/`wu`, and the 12-expert `pmc_gu12`/`down12` paths are out of scope
(unchanged). The optimization target is therefore not per-token weight re-reads; it is HBM2
utilization, occupancy/grid, barrier-induced VMEM drains, register/code-size pressure and staging
latency.

### W74 candidates

W74's `hsaco/` and candidate directory are byte-identical to the objects later observed in
`repo/build-gpu/hsaco` (the installed PMC GU4/GU6/DOWN6 hashes changed from the W74 baseline
`69927f90… / a2cbebcf… / 749a7708…` to the W74 candidate `e9956896… / 45b4f57f… / cce99a2c…`
mid-session; at the start of this task `repo/build-gpu` held the W74 baseline hashes). W74's GU4/GU6
candidate changes are active-owner staging/loader refactoring (observed static x4 sites 32→20,
instructions 2369→2308 / 2879→2818, GU6 VGPR 37→35, text -384/-384 B); its DOWN6 candidate is the
three-half-block staging variant (x4 sites 20→17, instructions 1897→1891). Verified ELFs match the
W74 report ceilings (GU4 33 VGPR/7424 LDS, GU6 35/9216, DOWN6 36/9992, 0 scratch, 0 spills). Static
counts below are from the W74 `baseline/*.{elf,isa}` and `candidate/*.{elf,isa}` artifacts and from
our fresh final objects.

### Static ISA / resource comparison

| object | code | VGPR | SGPR | LDS B | scratch/spills | `.text` B | insns | b96 sites | b128 sites | static `vmcnt(0)` | static barriers |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GU4 | incumbent baseline (repo HEAD source) | 33 | 76 | 7424 | 0/0 | 13600 | 2369 | 0 | 32 | 13 | 6 |
| GU4 | W74 candidate | 33 | 76 | 7424 | 0/0 | 13216 | 2308 | 0 | 20 | 12 | 6 |
| GU4 | **this work** | **38** | 87 | 7424 | **0/0** | **10432** | **1931** | **8** | 16 | 11 | 11 |
| GU6 | incumbent baseline | 37 | 84 | 9216 | 0/0 | 16672 | 2879 | 0 | 32 | 13 | 6 |
| GU6 | W74 candidate | 35 | 84 | 9216 | 0/0 | 16288 | 2818 | 0 | 20 | 12 | 6 |
| GU6 | **this work** | **38** | 87 | 9216 | **0/0** | **11944** | **2189** | **8** | 16 | 11 | 11 |
| DOWN4 | incumbent (no M4 object) | — | — | — | — | — | — | — | — | — | — |
| DOWN4 | **this work** | **38** | 56 | **4488** | **0/0** | **10612** | **2068** | **3** | 13 | 17 | 17 |
| DOWN6 | incumbent baseline | 36 | 56 | 9992 | 0/0 | 9688 | 1897 | 0 | 20 | 8 | 15 |
| DOWN6 | W74 candidate | 36 | 56 | 9992 | 0/0 | 9652 | 1891 | 0 | 17 | 8 | 15 |
| DOWN6 | **this work** | **38** | 56 | **6872** | **0/0** | **10612** | **2071** | **3** | 13 | 17 | 17 |

All final objects pass the strict gate (`logs/final_gate_staged_manifest.log`): explicit kernarg map
192/112 B, hidden X at 192/112, `kernarg_segment_size` 448/368, wave64, scratch 0, SGPR/VGPR spills
0, LDS ≤ 16 KiB, no flat/AS0, no `s_bfe_i64`, `.text` < 24,576 B. None of the existing incumbents
use `ld_b96` for Q3 (static b96 sites 0): their Q3 weight loader issues overlapping 16-byte
`buffer_load_dwordx4` for every 12-byte Q3 block plus a paired `buffer_load_dword` metadata load,
requesting 16 B and 4 B per 14-byte Q3 block (1.43× LSU/L1 request bytes; the row image is
contiguous so HBM sector traffic is largely unchanged, but L1/LSU pressure and VGPR footprint rise).
The b128-x4 column below counts all `buffer_load_dwordx4` sites, including activation staging in
the incumbents and our exact b128 activation/W4 loads. W74 reduces the static x4 count via loader
refactoring but keeps the 16 B Q3 loads and the same LDS.

Incumbent disassembly also shows why the bottleneck is not DRAM volume alone:

* **Fielded code bloat:** the incumbent GU6 `rows` body jump-threads per-owner branches into multiple
  copies of the K loop (2879 instructions / 16672 B). Our branchless `m` loop + opaque owner pins
  reduce the final ELF to 11944 B (-28.3% vs baseline, -26.6% vs W74) at 38 VGPR and zero spills.
* **Barrier-drain serialization:** baseline `__syncthreads()` lowers to `s_waitcnt lgkmcnt(0)` plus
  `s_waitcnt vmcnt(0)` ahead of `s_barrier`; weight loads issued before the activation publication
  barrier are drained there, exposing memory latency every K stripe. Our raw
  `s_waitcnt lgkmcnt(0); s_barrier` publication barriers intentionally keep independent weight VMEM
  loads in flight across the barrier (audit `barrier_hazards` counts these 1-outstanding prefetches
  and is diagnostic only; load-use hazards are 0 and terminal drain is OK).
* **DOWN staging register burst:** incumbent DOWN6 lets 2 threads/owner hold 3×`uint4` scale + 3×
  `uint4` sum (24 live registers) and 8 threads/owner hold 6×`uint4` activation codes (24 live
  registers) before storing. Our flattened staging spreads the same `n*48` + `n*12` `uint4` items
  over up to 256 threads (one item per thread, second pass only for `n=6` codes), removing that
  burst and enabling the `Act`/selector-workspace union.
* **LDS ceiling:** incumbent DOWN6 uses 9992 B because `vjcoprune::Workspace` (3120 B) is not
  aliased with `Act`; its `Act` + groups + route alone are ~6.7 KiB. The union plus template `MaxM`
  cuts DOWN6 LDS to 6872 B (-31.2%) and DOWN4 to 4488 B (new, smaller `owners[4]`/`Act[4]`).
* **Launch geometry:** incumbent GU4/GU6 and DOWN6 are launched with `gridDim.x = 240` =
  4 workgroups/CU on MI50 (16 waves/CU = 4 waves/SIMD), well below the 6-wave/SIMD resource ceiling.
  With the same 240 grid the nominal 33–38 VGPR objects cannot run more than 4 WGs/CU. The patch
  raises the GU grid to `verify_gu_grid(M)` (600/888 one-task WGs, dynamically scheduled by hardware
  at 6 WGs/CU where resident) and the DOWN grid to 360 (6 WGs/CU). Kernels accept both legacy 240 and
  the patched grid so a `--swap-one` hot-swap still runs correctly against the un-rebuilt host.

### Occupancy arithmetic (gfx906, 64 KiB VGPR/SIMD, 64 KiB LDS/CU, 256-thread WG = 4 waves)

`waves/SIMD = floor(256 / align_up(VGPR,4))`, `WGs/CU = min(waves/SIMD, floor(65536/LDS), 10)`.
38 VGPR → 40 → 6 waves/SIMD; 36/35/33 VGPR → 36 → 7 waves/SIMD. Thus our final objects fit
**6 waves/SIMD (24 waves/CU, 6 WGs/CU)**; DOWN6 LDS 6872 also allows 6+ WGs/CU, and DOWN4 LDS 4488
allows 6+ WGs/CU (8+ by LDS). We traded one theoretical VGPR wave ceiling (7→6 vs the baseline
33/35/36 VGPR) for a large reduction in `.text`, register spills (none) and actual resident WGs
(4→6 at the patched grid). At the legacy 240 grid both old and new are grid-limited to 4 WGs/CU;
the patched grid is the source of the occupancy gain.

## 2. New kernel design

### GU (`ops/kernels/vj_ds41_verify_pmc_gu.hiph`, compiled into `vj_verify_pmc_gu4/6`)

* **Exact codec loads and scalar MUBUF offsets.** Routed Q3 uses `raw_buffer_load_b96` (12 B) and
  `raw_buffer_load_b32` for the paired `{scale,zero}` metadata; shared W4 uses `b128`/`b16`.
  The wave-uniform row/K term lives in the MUBUF soffset SGPR (`srow + k*12`, `srow + 1920 + 2*k`,
  `srow = (32*ob+r)*stride`), so only the constant per-thread base `vc = half*stride + lane*12`
  and `vm = half*stride + (lane>>1)*4` live in VGPRs. Weight images are read once per unique expert
  and shared by every owning token.
* **Raw publication barriers.** `lds_barrier()` emits `s_waitcnt lgkmcnt(0); s_barrier`; weight
  VMEM loads are independent of shared-memory publication and stay in flight across it, waiting only
  when the first dot consumes them (no `vmcnt(0)` drain before barriers).
* **Three lean paths.**
  1. *Singleton routed (Q3)*: all 160 activation blocks are staged once into Tile slots 0..4 by 160
     lanes (48 B each), one publication barrier, no per-K barriers; 5 K-stripe weight reads per row
     in increasing block order.
  2. *Two-owner routed (Q3)*: owning tokens `t0/t1` are mapped to Tile slots 0/1 during staging, so
     each weight block feeds both owners; gate and up are fused; the K loop is software-pipelined
     one 32-block stripe ahead (stage loads are issued before weight loads, committed after them,
     then a raw publication barrier; weight loads remain in flight across the commit).
  3. *Generic routed n≥3 / shared W4*: all `MaxM` slots are computed branchlessly in two phases
     (gate then up); only owned activation slots are staged. Opaque zero-dependency pins
     (`zero_dep`/`pin_le_dep`, which compile to harmless `v_and`/`v_add` yielding 0) serialize the
     per-owner dot blocks so LLVM cannot hoist all unpacked weight words/temporaries across owners
     (this was the cause of 48 VGPR + 176 spill instructions in the first draft) and so `tid_now()`
     keeps staging constants inside the task loop instead of spilling prologue bases.
* **Task loop / grid.** `for task = blockIdx.x; task < count*24; task += gridDim.x`; accepts legacy
  `kGrid=240` and `verify_gu_grid(M)` (600/888). Epilogue (`swiglu`/Q8 max/sum/store, shared zero
  fill, duplicate-slot stores) is the incumbent code copied verbatim.
* **Arithmetic order.** Per owned token, blocks are consumed at `b = k + lane` for
  `k = 0,32,64,96,128` in increasing order; `dot_q3_lo`/`dot_q3_hi` (or `dot_q4_bias_lo/hi`), the
  same `fmaf(sc, fmaf(-zp, sum, d), acc)` / `fmaf(sc, float(d - 8*sum), acc)` and the same 32-lane
  XOR reduction (`sum32`) and Q8 rounding are used. Gate/up ordering inside the pair/generic paths
  only interleaves independent accumulators.

### DOWN (`ops/kernels/vj_ds41_verify_pmc_down.hiph`, compiled into `vj_verify_pmc_down4/6`)

* **Exact codec loads / scalar offsets.** Q3 uses `b96` codes + paired `b32` metadata; shared W4 uses
  `b128` + `b16`. Uniform row offsets are in the soffset SGPR; per-thread bases
  `(tr*stride + b*width)` / `(tr*stride + meta-lane)` are VGPRs and constant across tasks.
* **Flattened staging.** `n*48` code `uint4` items and `n*12` scale/sum `uint4` items are distributed
  over threads `0..255` (one item per thread, with the second code item only for the n=6 case),
  instead of 8/2 lanes bursting 24 registers. The staging maps produce the same `Act` records as the
  incumbent (`Act::index(k,half) = half*24+k`, `sc[24]`, `sum[24]`).
* **Raw publication barriers + weight lookahead.** Weight blocks `w0..w2` are issued before the raw
  `lgkmcnt` barrier; their VMEM loads stay in flight across it and are consumed at the owner dots.
* **Split stream scheduling + balanced shared tasks.** Routed tasks `u < live` run
  `task = blockIdx.x; task < live*160; task += gridDim.x`. Shared W4 row blocks are assigned at
  offset `(live*160) % gridDim.x` so they land first on the workgroups that have one fewer routed
  task; with the patched grid 360 this gives max-once coverage and near-optimal balance for M=4/6.
  The legacy grid 240 remains accepted for hot-swap.
* **LDS union and MaxM template.** `union WorkspaceOrAct { Act act[MaxM]; Workspace ws; }` is safe
  because the Coprune/AcceptMoE selector finishes (with its own `__syncthreads`) before any task
  writes `Act`; `groups[kMaxPairs+1]`, `route[kMaxPairs]`, `renorm[MaxM]` and `Act[MaxM]` shrink for
  the M=4 object. Shared `n` uses runtime `a.M`, so the down6 object also stays correct for M=2..6
  (legacy hot-swap on M=4 runs the down6 object).
* **Arithmetic order.** For each owner: blocks `b`, `b+8`, `b+16` in that order, the same
  `dot_q3_lo/hi` (or `dot_q4_bias_lo/hi`), the incumbent's exact
  `fmaf(scale, float(d) - h2f(meta>>16)*float(sum), acc)` for Q3 and
  `fmaf(scale, float(d - 8*sum), acc)` for W4, `sum8` over the 8 row lanes, and identical
  `slot_offset(M,m,s,row)` / route-multiply stores. The classification / selector code is a direct
  copy of the incumbent (same `compact`, `owner`, group order, zero-fill rule, `renorm` multiply).

## 3. HBM2 efficiency analysis

### Exact logical bytes and floors (3×MI50 TP3, 715 GB/s empirical per card)

Per routed expert per layer per rank: Q3 gate+up `2 × 768 × 2240 = 3,440,640 B`; Q3 down
`5120 × 336 = 1,720,320 B`; total `5,160,960 B` (matches the W75 audit `3 × 1,720,320`). Shared W4
per layer: gate+up `2 × 768 × 2880 = 4,423,680 B`, down `5120 × 432 = 2,211,840 B`; total
`6,635,520 B`. Over 40 layers:

| M / nominal U | GU B (routed+shared) | GU floor @715 | DOWN B (routed+shared) | DOWN floor | MoE total floor | Whole verify B / floor |
|---|---:|---:|---:|---:|---:|---:|
| M=4, U=18 | 2,654,208,000 | **3.712 ms** | 1,327,104,000 | **1.856 ms** | 5.568 ms | 5,708,847,104 / **7.984 ms** |
| M=6, U=24 | 3,479,961,600 | **4.867 ms** | 1,739,980,800 | **2.434 ms** | 7.301 ms | 6,947,477,504 / **9.717 ms** |

For other route unions U: `GU_floor = (3,440,640 U + 4,423,680)*40/715e9`, `DOWN_floor =
(1,720,320 U + 2,211,840)*40/715e9`; MoE is ~69.7% (M4) / ~75.1% (M6) of all verify logical bytes.
The audit notes actual U per layer is model/route dependent; the floors above are nominal.

### What the live logs actually show

`w75_astra_verify_sub14ms_crush/live_verify_mri.log` pos=33 M=6 (candidate stack with zero-host,
combine_v5, one-submit) reports a stamped GPU total of `30.752 ms`, with live `gpu_wait ≈29.26 ms`
(scale ≈0.951). Per-kernel stamped deltas from that MRI line (live = ×0.9515) are:

| family / kernel (40 calls unless noted) | stamped ms | live ms | HBM2 floor / note |
|---|---:|---:|---|
| `vj_verify_pmc_gu6` | 5.854 | 5.57 | floor 4.87 ms (U=24) → **87.4% of roof** |
| `vj_verify_pmc_down6` | 3.574 | 3.40 | floor 2.43 ms (U=24) → **71.6% of roof** |
| `vj_verify_macro_router` | 3.930 | 3.74 | 3.9 ms inside attention macro, not HBM-bound |
| `vj_ds41_verify_ar_post_v5` | 2.134 | 2.03 | wire floor ~1.4–1.9 ms |
| `vj_woa_w4_verify_v3` | 1.945 | 1.85 | trunk/W4 share of 1.302 GB trunk (floor ~1.82 ms total) |
| `vj_verify_dense_v5_m6_w4a8` (41x) | 1.750 | 1.67 | same trunk block |
| `vj_verify_macro_chain` / `macro_attn` | 1.585 / 1.540 | 1.51 / 1.47 | fused HC/CSA/ROPE macro chain |
| `vj_verify_dense_v5_m6_w4a4` (40x) | 1.179 | 1.12 | trunk block |
| `vj_verify_dense_v5_quant` (42x) / `w4a8`+`q8` | 0.484 / 0.449 | 0.46 / 0.43 | dense aux |
| `vj_verify_pmc_pre6` / `pmc_hc6` | 1.394 / 1.176 | 1.33 / 1.12 | HC matrices floor 0.22 ms |
| `vj_ds41_verify_combine_v5` | 1.215 | 1.16 | SOL DOWN combine (REDUCE v5 folds AR) |
| `vj_ds41_micro_rms` (44x), `head_batch`, `dspark_*`, `engram*`, `fp4/idx/pool` | ~2.5 total | ~2.4 | many small packets |

Older live logs agree on the kernel-level efficiency: W44 M4 `gu_m4_compact = 4.216 ms` (floor 3.712
→ 88.0% roof) and `down_v5 = 2.687 ms` (floor 1.856 → 69.1% roof); W44 M6 `gu_m6_compact = 5.852 ms`
(83.2% roof at U=24; W71's U estimate was 27–35) and `down_gemv_v3_m6 = 4.089 ms`. The supplied
35.2 ms anchor is a different/older configuration than the 29.26 ms live W75 log; both are quoted here
as context, not as A/B measurements of this work.

**Main conclusion from the data:** the incumbent GU kernel is already at ~83–88% of the nominal HBM2
roof and DOWN at ~69–72%, so the 29–35 ms total is **not** explained by a 3× MoE slowdown. The
remaining time is spread across non-MoE families — dense trunk+WOA (~5.5 ms live vs ~1.8 ms floor),
attention/router macro (~6.7 ms live and not HBM-bound), BAR0/AR+combine (~3.2–4.7 ms vs ~1.4–1.9 ms
wire), and HC/norm/head micro-kernels (~2.4 ms vs ~0.2 ms HC floor). Even perfect 100%-roof MoE GU
and DOWN would save at most ~1.7 ms live at nominal U=24 (GU 5.57→4.87, DOWN 3.40→2.43); reaching a
12–14 ms *total* verify requires optimizing those dense/WOA, router/attention-macro, HC and AR
families as well. The static work here can only close the MOE portion of the gap.

### Expected effect of the new MoE objects (static, not measured)

* **Removed barrier-induced VMEM drains:** both GU and DOWN weight loads are issued before raw
  `lgkmcnt` barriers and are not drained there. Incumbent barrier sites are preceded by
  `s_waitcnt vmcnt(0) lgkmcnt(0)` (e.g. GU6 `0x1E4C`, DOWN6 `0x33E4` in the baseline ISA); the new
  audit reports the publication barriers with a single intentionally outstanding VMEM prefetch and
  zero load-use/terminal-drain hazards (`logs/final_audit.log`). Static total `vmcnt(0)` sites are
  not a direct measure of dynamic drains (they also cover staging/dot/terminal waits), which is why
  the audit's per-barrier state is the relevant evidence. This targets latency hiding within the
  same 143 KB (GU) / 10.75 KB (DOWN) task streams.
* **Occupancy and tail (modeled):** patched grids raise resident WGs from 4/CU (16 waves/CU) to
  6/CU (24 waves/CU) with dynamic one-task GU WGs and balanced 360-WG DOWN persistent WGs. At
  nominal U=24, M=6 GU launches 600 active one-task WGs on an 888-WG grid (360 resident; the old
  240-WG static loop needed 3 task rounds for 600 tasks, with only 120 WGs in the last round); M4
  GU launches 456 tasks on a 600-WG grid. DOWN M4 has 2880 routed + 160 shared tasks on 360 WGs:
  exactly 8 routed per WG plus shared assigned first to 160 WGs (max 9 vs 8); M6 has 3840 routed +
  160 shared (240 WGs get 11 routed, 120 get 10; balanced shared mapping gives max 12 vs 11 optimal
  ceil(4000/360)). Because the old grid was limited to 4 WGs/CU, the new 360/888 grids are what
  unlock the 6-wave/SIMD occupancy; no measured speedup is asserted.
* **LSU/L1 request bytes:** Q3 `b96` removes the 16 B-for-12 B overlap and duplicate metadata
  lane requests (GU 32→16 b128 sites +8 b96; DOWN 20→13 b128 +3 b96 sites). For contiguous row
  images this does not materially change HBM sector bytes, but it cuts L1/LSU issue pressure and
  frees 1 VGPR per Q3 code block (used to keep 0 spills at 38 VGPR) and reduces `.text` 24–28% for
  GU and 31% LDS for DOWN6.
* **Flattened DOWN staging** removes the 24-register burst and reduces the critical staging path to
  one `uint4` per active thread, while preserving the exact `Act` record.
* **No DRAM byte reduction is claimed** for routed MoE: the weights are still read once per unique
  expert, which the incumbent already did. The expected gain is utilization/latency/tail, not fewer
  logical bytes.

## 4. ABI, hot-swap and patch

* Symbols and kernargs are unchanged for GU4/GU6/DOWN6; `vj_verify_pmc_down4` is the new 112 B-arg
  symbol with hidden X at 112 (`logs/final_elf_meta.log`). All four ELFs have
  `kernarg_segment_size` 448 (GU) / 368 (DOWN), wave64, 0 scratch/spills.
* **0.2 ms hot-swap:** the un-rebuilt host launches grid 240 for GU/DOWN and the new kernels accept
  `gridDim.x == 240` (legacy) as well as the patched grids. Replace one object module in the active
  `hsaco_dir` via `vj_hot_client.py --swap-one <module name> <path to our hsaco>` (e.g.
  `vj_ds41_verify_pmc_gu6.hsaco`, `vj_ds41_verify_pmc_gu4.hsaco`, or
  `vj_ds41_verify_pmc_down6.hsaco`). The `down4` object is only selected by a rebuilt host; on a
  legacy M=4 host the `down6` object handles M=4 correctly (runtime `a.M` shared count) and the new
  `down6` object is the one to swap.
* **Patch contents:** the two new headers; guarded PMC paths in `gu_compact.hip`/`down_v5.hip`
  (non-PMC branches and `GU_REGS`/`MaxM` preserved); `vj_ds41_verify_pmc.hpp` adds
  `vj_ds41_verify_pmc_down4.hsaco` and selects it for `m <= 4`; `pmc.abi` adds
  `vj_verify_pmc_down4=112`; `hsaco_gates.txt` classifies the new kernel as `stream`; CMake registers
  `pmc_down4` with `-DVJ_VERIFY_MAXM=4`; `core/ds41_dispatch_hot.cpp` uses
  `verify_gu_grid(M)` for PMC GU M≤6 and grid 360 for PMC DOWN M≤6, gated by `verify_pmc_kill_on()`
  and `!q2_moe_on()` so Q2/alternate objects and M12 keep their existing grids.
* **Non-PMC control:** recompiling the staged `vj_ds41_verify_down_v5.hip` without `VJ_VERIFY_PMC`
  and the staged `vj_ds41_verify_gu_compact.hip` for M6 non-PMC produces byte-identical objects to
  the repository build (`logs/nonpmc_control.log`: `2aab5397…` and `4e5458b5…`). Only the PMC code
  paths changed.

## 5. CPU parity evidence and verification limits

All harnesses are host C++17 compiled with `-ffp-contract=off`; they model the incumbent and new
address expressions independently and use exact `fmaf`, integer dot, butterfly reductions and half
conversion. Full logs are in `logs/cpu_parity_*.log`.

* **GU parity (`gu_parity.cpp`, M=4 and M=6):**
  * exhaustive weight code/meta address+value equivalence for every row/block/lane/K-stripe, routed
    Q3 gate/up and shared W4;
  * staging equality for every mask/path: baseline `rows` vs new owner staging, baseline `rows` vs
    new pair slot0/1 remap for every 2-owner mask, shared W4, baseline single striping vs new
    single staging for every token;
  * full path arithmetic parity (bitwise float compare of gate/up y for every owned token/row):
    baseline rows vs new single (n=1), pair (n=2), generic (n≥3), shared W4 generic, plus baseline
    single vs baseline rows self-check, over M4/M6 mask sets and ob=0,7,23;
  * task-coverage check for grids 240/600/888.
  Output: `GU M=4 parity OK …`, `GU M=6 parity OK …`.
* **GU epilogue (`gu_epi_parity.cpp`, M=4/M=6):** 5 route patterns (random duplicates, all distinct,
  duplicate slots within a token, mixed negatives, all-inactive) through host
  `vjverify::compact::schedule`; verifies old grid 240 vs new full grid produce bitwise-identical
  `eaq/eas/easum` and every byte/element is written exactly once (including shared nonzero slot and
  zero-fill of dropped routed slots). Output: `GU epilogue M=4/6 parity OK …`.
* **DOWN parity (`down_parity.cpp`, M=4/M=6, 6 route patterns):** exhaustive Q3/W4 weight
  address+value equivalence for all 5120 rows × 24 blocks; `Act` staging equality (all `q`, `sc`,
  `sum` words) for every routed and shared group; real dot arithmetic (`dot_down`) comparing
  baseline tile results against new dot/write results for all groups on multiple row blocks plus
  shared; full-layer mock scheduling/coverage comparing old grid 240 vs new grid 360 with every one
  of `M*7*5120` partial elements written exactly once and bitwise-equal. Patterns include live=0,
  live=np (all distinct), duplicates, zero weights and `-1` ids (live up to 13/18/24/36). Output:
  `DOWN M=4/6 parity OK …`.
* **Limits:** these are CPU simulations of the source arithmetic/addressing/scheduling, not execution
  of the gfx906 HSACO instructions. The device `vjcoprune::Workspace` selector path was copied
  verbatim from the incumbent and is not separately simulated here (its workspace/LDS aliasing is
  only compile/gate verified); only `cp=am=0` routing is modeled. No live route-union, timing,
  acceptance or greedy-token parity was measured. Before promotion: apply the patch, rebuild and
  gate via CMake manifest, verify loaded module hashes/paths with `--swap-one`, run same-route A/B
  median/p95 per kernel and end-to-end (including rejected-position undo), and compare exact
  per-position verifier outputs/token IDs against the incumbent; keep `VJ_DS41_VERIFY_PMC_KILL=1`
  constant in both arms and test M=4/M=6 separately (including the new down4 selection).
