# W59 — Raw M=1, gfx906, offline only

Try **`w59_dual_reverse`** and **`w59_csa_fold`** first for unchanged replay packets. **`w59_dual_mail`** is the compact 512-thread experiment; **`w59_dual_half`** tests the original 256-thread chain geometry. Each stem has `.hip`, `.hsaco`, `.json`, `.audit`. Keep the local `.hiph` files alongside the sources. No checkout edits or GPU runs.

| Stem | WGs × threads | VGPR/SGPR | LDS B | ELF `.text` B | fused x4/wait |
|---|---:|---:|---:|---:|---:|
| w59_dual_reverse | current × 512 | 40/95 | 7452 | 16444 | 30/35 = 0.857 |
| w59_dual_mail | 180 × 512 | 40/93 | 7476 | 16984 | 30/36 = 0.833 |
| w59_dual_half | 360 × 256 | 40/93 | 7500 | 16984 | 30/36 = 0.833 |
| w59_csa_fold | current × 256 | 38/66 | 10400 | 17328 | 12/19 = 0.632 |

All passed the hard gates: Wave64, zero scratch/spills, flat ops, `v_mul_lo_u32`, `s_bfe_i64` and reported hazards. Drains OK. Whole sections slightly exceed 16 KiB, below caps. `--audit` still flags low x4/wait (diagnostic threshold 2.5). Same-toolchain references: W58B 18612 B, four MUL32, 66/49; W56B fused 9368 B, LDS 15484, 6/21 = 0.286. Rolling the 20 HC stripes in pairs removes 36 static x4 sites, not executed loads. Static ratios are not throughput measurements.

## Launch binding

The Raw fusers are in **`core/vm_engine.cpp`**, not `core/ds41_dispatch_hot.cpp`. `RawSlice::Rank::fuse_dual_chain` (~14569, `VJ_DS41_RAW_DUAL_CHAIN_FUSE=1`): `vj_ds41_sol_dual_chain.hsaco`, symbol `vj_ds41_sol_dual_chain`, by-value dual 160 + chain 256, hidden X at 416. Current grid = `104+1024+1+ceil(side_pairs/512)` WGs. For compact variants replace only the **fused output** `sp.grid_x = ...` line, retaining input eligibility checks and `sp.barrier=1`:

```cpp
(void)side; sp.grid_x = 180u * sp.block_x;                  // mail; block_x remains 512
// OR
(void)side; sp.block_x = 256u; sp.grid_x = 360u * sp.block_x; // half
```

Both use 92160 **workitems**. Rebuild replay packets; do not hot-swap these onto old grids. Side counts come from non-ring descriptor rows. `half` keeps 104 producers and one collapse per projection WG, using four 8-row passes instead of two 16-row passes. The 256-thread HC reduction and Wave64 RMS order are unchanged.

`fuse_csa` (~14586): use `w59_csa_fold.hsaco` as **`vj_ds41_sol_csa.hsaco`**. Both `vj_ds41_sol_csa` (128) and `vj_ds41_sol_csa_woa` (128 + 48, hidden X 176) are present. No host change: `4*lh + 512*groups` = 1624/2132/1620 WGs by rank.

## Scheduling and progress

The supplied W58B delta is ~44 µs/token, ~1.1 µs per saved launch. Old code loses 103 producers plus every helper sampling early, charges every WG retirement, and serializes claims on one word. It can leave one WG with 168/176 projection tiles; actual participation is unmeasured. At 512 threads, 16 half-waves cover 64 rows vs 32 at 256, so every missed worker matters more. W56B similarly loses three planes/head before fan-in and repeatedly stages 8 KiB per four rows. 1.60 ms/40 is **40 µs** per layer.

* **Reverse:** only `n=max(104,jobs+32)` WGs participate on live grids. One agent atomic word at `d.counters+64` counts producers in the low byte, non-closer decisions above it. At producer 104's linearization, `e` decisions have timed out. The `n-1-e` later decisions own descending ranks `[0,n-1-e)`; the closer owns the remaining suffix, clipped to jobs. No tile-loop tickets. Only the unique combined terminal value resets; nobody polls after deciding. Still one shared RMW per decision.
* **Mail/half:** static homes, one bit each in 6/12 words following the fan-in in the first 128-byte counter line. Home and closer each XOR that bit exactly once. Home first = delegated; closer first = home executes. Second toggle restores zero. Closer delegates its own home before publishing and scans only returned set bits. One ring home, striped side homes, then 176/352 projection homes. No retirement counter.
* **Fold:** same XOR rendezvous for 64 homes/group, reusing all four planes/head as workers. Only final planes publish. If WoA overlaps queries, all heads join one fan-in before any group starts; otherwise each group joins separately, including edge clears. Plane counter word 0 is untouched by the protocol; word 1 is fan-in and word 2 on separate lines holds masks. CSA values and WoA staging share LDS across a WG barrier. Stage once per 16 rows, two passes of two rows/wave. Unchanged stage8, XOR correction, lane then lane+64 FMAs, XOR32 then 16/8/4/2/1 reduction. Online attention and ordered plane merge unchanged.

**No resident-grid assumption.** 38/40 VGPR round to 40: floor(256/40)=6 waves/SIMD, 24/CU, 60 CUs → 180 eight-wave or 360 four-wave WGs maximum. Rounded LDS fits: 3×7680, 6×7680 or 6×10752 ≤65536 B; old CSA needed 15872 rounded, limiting it to four WGs/CU. These are ceilings, not admission guarantees. Producers finish before polling. One lane polls at most 64/128/160 times (reverse/mail/fold); polls only hint, agent ACQ_REL RMW decides. Producers fence all waves and synchronize before publication; receivers synchronize and fence before consuming. A timed-out WG can temporarily occupy a slot but always releases it without needing another WG. Even all helpers first, the closer never waits and can do all abandoned work. Worst-case serialization remains possible. Scratch starts zero and reuse requires the existing AQL ordering.

## Evidence and limits

`VJ_ALLOW_GPU=0 bash build.sh w59_*.hip` runs both requested commands. See `build.log`, `strict.log` (additional source/ABI gate), `SHA256SUMS`, `privacy.log`. `bash parity.sh` compares extracted candidate dual/chain and WoA lane arithmetic bytewise against CPU references, plus upstream HC/ring/CSA tests and corruption controls. `VJ_ALLOW_GPU=0 python3 verify.py` checks ELF/ISA, 11550 reverse cases, mailbox interleavings, coverage and reset including alias modes. `derive.py` regenerates private math includes from the checkout. CPU tests do not execute the HSACOs or prove GPU token parity, visibility or speed; those require coordinator validation.
