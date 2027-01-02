# W77 Opus: the verify trunk dense/attn crush (gfx906 / MI50, offline)

Scope: the six kernels that take 10.13 ms of the 30.752 ms live 40L VERIFY_MRI (M=6, pos=33).
Everything here was produced offline: CPU, compilers and python only. Nothing ran on a GPU, and no
`/dev/kfd` or `gpuq` was touched. **None of the ms figures below is measured.** Each projection is a
bandwidth/latency model anchored to the live per-call times. The first GPU run has to confirm them
(see "How to validate on GPU").

Run `./check.sh` to reproduce every offline claim. Its log is `logs/check.log`.

## 0. Summary

| kernel (live) | calls | live ms | µs/call | HBM2 floor µs | status in this drop | projected µs/call | projected ms | Δ ms |
|---|---|---|---|---|---|---|---|---|
| `vj_verify_dense_v5_m6_w4a8` → `vj_verify_dense_v6_m6_w4a8` | 41 | 1.750 | 42.7 | 7.2 (dual) | **new kernel + host patch**, bit-exact | 12–14 (40 dual) + Engram call unchanged | 0.55–0.63 | **−1.1 to −1.2** |
| `vj_verify_dense_v5_m6_w4a4` → `vj_verify_dense_v6_m6_w4a4` | 40 | 1.179 | 29.5 | 12.4 | **new kernel + host patch**, bit-exact | 16–18 | 0.64–0.72 | **−0.45 to −0.54** |
| `vj_verify_macro_chain` | 40 | 1.585 | 39.6 | 12.4 | **drop-in hsaco** (same symbol/ABI), bit-exact | 15–18 | 0.60–0.72 | **−0.86 to −0.98** |
| `vj_woa_w4_verify_v3` → `vj_woa_w4_verify_v4` | 40 | 1.945 | 48.6 | 9.9 | **new kernel + host patch**, bit-exact | 12–15 | 0.48–0.60 | **−1.34 to −1.46** |
| `vj_verify_macro_attn` | 40 | 1.540 | 38.5 | — (latency) | see §5 | see §5 | | |
| `vj_ds41_verify_ar_post_v5` | 40 | 2.134 | 53.4 | PCIe-bound | design only (§6), no code | — | 2.134 | 0 |

The three kernels in this report's own code are projected to save **2.4–2.7 ms**. §7 gives the total.

## 1. The finding that drives every fix: on gfx906 a barrier drains the weight stream

TheRock 7.12 LLVM emits `s_waitcnt vmcnt(0) lgkmcnt(0)` in front of **every** `s_barrier` for gfx906:

- It does so even when the fence is `__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local")`, which is LDS-only.
- gfx906 has no back-off barrier, so the compiler must assume outstanding VMEM may alias LDS.

Every global load in flight at a barrier is therefore waited for. That covers weight prefetches, not just the
activation staging the barrier protects.

Effect on the existing kernels:
- **dense_v5** restages a 1024-column activation slice (span = 32 blocks) behind two `__syncthreads` per K step.
  - K=5120 W4A8 costs 10 barriers per call. K=3072 W4A4 costs 6.
  - At each barrier the weight pipeline drains to zero, and each lane refills only a few 16 B blocks before the next drain.
  - The strict-gate audit shows `x4/wait` = 2.75 (W4A8).
- **macro_chain** (M12 tile path, M=6 live) goes through five serialized stage→barrier→consume round trips for K=1280.
  - It computes 12 token columns although only 6 are live.
  - `x4/wait` = 0.20.

The fix pattern used below:
1. Stage the **whole** K activation image for all tokens into LDS once.
2. Take **one** barrier.
3. Stream the weight row barrier-free with a rolling multi-block prefetch.

Half the prefetch ring is issued *before* the staging loads, so the single barrier overlaps them.

Making LLVM keep that shape needed three extra pieces (each one was required; see `tmp/` for the failed variants):
- **Link chain (empty asm).** Each token's LDS index, and the unpacked weight, pass through
  `asm volatile("" : "+v"(i) : "v"(back2))`, where `back2` is the bit pattern of the FMA result from two tokens
  earlier. This emits no instruction.
  - Without it, LLVM hoists every ring slot's `ds_read` to the top and sinks the dots to the epilogue.
  - That produced 85 VGPR with spills.
  - `sched_barrier(0)` alone does not stop this, because the motion happens at IR level.
- **Branch-free steady loop.** The loop is a `do … while` with a peeled drain and `sched_barrier`s, so no zero-trip
  copy of the ring is emitted.
- **Compile flag.** `-mllvm -disable-machine-licm`, the same flag the manifest already uses for dense_v3/v4/v5.

## 2. dense_v6: barrier-once M≤6 trunk GEMV (W4A8 dual and W4A4)

Files:
- `src/ops/kernels/vj_ds41_verify_dense_v6.{hpp,hip}`
- `hsaco/vj_ds41_verify_dense_v6.hsaco`
- Symbols `vj_verify_dense_v6_m6_w4a8` and `vj_verify_dense_v6_m6_w4a4`.
- Kernarg: the unchanged `vjdensev3::DualArgs` (104 B).

### Live shapes (decoded from the base6 packets, rank 0, pos 32)

| step | format | rows | K | v5 grid | v6 grid × threads |
|---|---|---|---|---|---|
| wq_a + wkv dual (40×) | W4A8 | 1280 + 512 | 5120 | 76 × 192 | 56 × 512 |
| Engram (1×) | W4A8 | 8544 | 6144 | 356 × 192 | stays v5 (K blocks 192 > 160 LDS image) |
| wo_b (40×) | W4A4 | 5120 | 3072 | 214 × 192 | 160 × 256 |
| Q-B (folded into macro_chain) | W4A4 | — | 1280 | — | stays v5; `fold_chain` matches the v5 object, and v6 rejects K=1280 |

### Geometry

32 output rows per WG.

| format | threads per WG | row layout | tokens per thread | LDS image | prefetch ring |
|---|---|---|---|---|---|
| W4A8 | 512 | 8-lane group per row | 3 (Split = 2) | 34,560 B (whole K = 5120 for 6 tokens) | 5 blocks per lane |
| W4A4 | 256 | 8-lane group per row | 6 | 15,376 B (4 WGs/CU fit in 64 KB) | 4 blocks per lane |

- **W4A8:** 1 WG per CU. All 56 WGs are co-resident on 56 of the 60 CUs.
- **W4A4:** all 160 WGs are co-resident (2.7 per CU).

Bytes in flight: 56·512·5·16 B ≈ 2.3 MB (W4A8) and 160·256·4·16 B ≈ 2.6 MB (W4A4). Both are above the ~1.4 MB that
Little's law needs at 715 GB/s and ~2 µs latency.

### Bit-exactness

Every output float is bit-identical to v5, because each of these is unchanged:
- Lane l of a row's 8-lane group owns blocks l, l+8, … in ascending order.
- Each block is consumed with the v3 integer dot order and `fmaf(float(d), f16(scale)*sc, acc)`.
- The reduction is the same xor-4/2/1 `ds_swizzle` tree (0x101F/0x081F/0x041F), and lane 0 stores.

Splitting tokens across two threads (W4A8) changes no rounding, because token chains are independent.

### Strict gate

`fast_lab/compile_hsaco.sh`, `-mllvm -disable-machine-licm`; also re-run from the patched overlay.

| kernel | VGPR | SGPR | LDS B | scratch | .text B | barriers (static/dynamic) | gate | `hsaco_gates.txt` class |
|---|---|---|---|---|---|---|---|---|
| v5 m6_w4a8 (baseline) | 38 | — | 6,912 | 0 | — | 2 / 10 | PASS | stream |
| **v6 m6_w4a8** | **52** | 46 | 34,560 | **0** | 8,332 | **1 / 1** | **PASS** | tiled (≤64) |
| v5 m6_w4a4 (baseline) | 39 | — | 3,856 | 0 | — | 2 / 6 | PASS | stream |
| **v6 m6_w4a4** | **45** | 48 | 15,376 | **0** | 6,392 | **1 / 1** | **PASS** | stream (≤48) |

Why 52/45 VGPR, over the ≤40 default, is justified:
- **W4A8:** occupancy is set by LDS (1 WG = 8 waves per CU), not by VGPRs. The extra registers hold a 5-deep ×16 B
  ring per lane, which is the whole point of the kernel.
- **W4A4:** 45 VGPR still allows 5 waves/SIMD. The 4 WGs/CU that LDS permits need only 4.

The audit's `low_x4_per_wait` flag (2.00 and 1.33) is expected: the steady loop waits per slot (`vmcnt(depth−1)`),
not per burst.

### CPU parity

`tests/test_ds41_verify_dense_v6_cpu.cpp`; log `logs/cpu_dense_v6_overlay.log`. **PASS, 0 mismatching floats over 13
cases.** The cases:
- the live W4A8 dual M=6 K=5120 1280+512 (grid 56);
- the live W4A4 M=6 K=3072 5120 rows (grid 160);
- M=2..5;
- K = 2560/3840/4096/2048;
- ragged row counts, and an A/B split at a wave boundary.

Oracles and checks:
- Two oracles: v5's own `stage`/`product` per thread, and `vjdensev3::replay`.
- Sentinels catch out-of-range writes.
- A negative control (reversed block chain) must be detected.
- The host contract must reject Engram 8544×6144, Q8, `flags≠0`, cols=1024, and an A/B split off a wave boundary.

### Projection

- **W4A8 dual:** 5.16 MB → 7.2 µs at 715 GB/s.
  - Add ~1 µs for the stage overlap, and the launch, ramp and tail of 56 WGs.
  - Gives 12–14 µs, against 42.7 µs live (the live average still includes the single Engram call).
- **W4A4:** 8.85 MB → 12.4 µs at the floor. Gives 16–18 µs, against 29.5 µs live.

## 3. macro_chain: M=6 fast path inside the same kernel (drop-in)

Files:
- `src/ops/kernels/vj_ds41_verify_macro_chain.hip` (modified copy)
- `src/ops/kernels/vj_ds41_verify_macro_chain6.hpp` (new)
- `hsaco/vj_ds41_verify_macro_chain.hsaco`

Same symbol `vj_verify_macro_chain`, same 272 B `Chain` kernarg, and the same 390 × 256 grid. **It is a true
drop-in, with no host change.**

### The live Q-B projection

24 heads × 512 rows = 12,288 rows, K = 1280 (W4A4), M = 6. That is 8.85 MB of weights → 12.4 µs floor. Live:
39.6 µs.

### The new `query6()` path

It runs when `vjmacro6::fast_ok(M, cols)` holds: M ≤ 6, cols % 256 == 0, and cols/32 ≤ 40.

1. Issue the lane's whole 5-block weight ring. K = 1280 is 40 blocks = 8 lanes × 5, so each lane's full share of
   the row is in flight at once.
2. Stage the 6-token K image: 4,800 B, wave v owns tokens v and v+4.
3. **One** barrier.
4. 5 slots × 6 tokens of dots, linked with the same asm chain as dense_v6.
5. The epilogue, which is now shared with the M12 path through `emit_rows<MT>()`: the swizzle tree, the RoPE tail,
   and the store.

M > 6, or any other K, keeps the unchanged M12 per-step path. Side WGs are untouched.

### Strict gate (manifest flags: none)

| kernel | VGPR | SGPR | LDS B | scratch | .text B | gate | class |
|---|---|---|---|---|---|---|---|
| baseline | 38 | — | 4,992 | 0 | 9,128 | PASS | stream |
| **new** | **41** | 57 | 10,560 | **0** | 14,132 | **PASS** | stream (≤48) |

41 VGPR is still 5 waves/SIMD. LDS stays below the 16.1 KB occupancy cliff. The ISA confirms the sequence:
5 × `buffer_load_dwordx4` (weights), then staging, then a single `s_barrier`, then 30 dot groups.

### CPU parity

`tests/test_ds41_verify_macro_chain6_cpu.cpp`; log `logs/cpu_macro_chain6_overlay.log`. **PASS, 0 mismatches.**
- The oracle is the M12 per-step tile path (`StageStorage<12,8>` + `vjdensev3::consume<12,kW4A4>`).
- Cases: M = 6..1, the live 12288 × 1280 shape at M=6 (0 / 73,728 outputs), and cols 1024 and 256.
- Negative control: 73 / 3072 mismatches, detected.

### Projection

15–18 µs against 39.6 µs live. The difference: no 12-column waste, no 5 serialized barrier drains, and 2.9 MB in
flight.

## 4. woa_v3 (`vj_woa_w4_verify_v3`)

A subagent wrote this kernel; I re-ran the gate, the parity test and the overlay build myself. Full notes:
`woa/NOTES.md` and `woa/host_dispatch.md`.

Integrated files:
- `src/ops/kernels/vj_ds41_verify_woa_v4.{hip,hpp,kernargs}` (namespace renamed `vjverify::woa4`, so it no
  longer shares the gu-v4 `vjverify::v4` namespace)
- `src/tests/test_ds41_verify_woa_v4_cpu.cpp`
- `hsaco/vj_ds41_verify_woa_v4.hsaco`
- Symbol `vj_woa_w4_verify_v4`, with the unchanged `v3::WoAArgs` (56 B) and the unchanged prep packet and Q8Block
  scratch layout.

### Diagnosis

The live launch is 128 × 3 WGs × 256 threads (1,536 waves, 32 VGPR). Each 16 B weight block triggers a
*dependent* chain of 6-token Q8 activation loads, 40 B each: `lo → wait → 4 dot4 → hi → wait → 4 dot4 → fma`.
- That is 12 VMEM waits per block (`x4/wait` 1.08), or about 72 dependent L1/L2 round trips per wave.
- Activation request traffic is 94–113 MB per call, against **7.08 MB** of weights (floor 9.9 µs).
- One group's activation set (36.9 KB) does not fit the 16 KB L1, so most of that traffic goes to L2.
- Effective bandwidth is 146 GB/s, about 20% of peak.

### v4

1. **Grid:** 40 × 3 WGs × 512 threads, so 120 WGs: 2 per CU, all co-resident.
2. **Staging:** each WG stages its group's 6-token activation set into LDS once. That is 30,720 B, in a
   bank-conflict-free layout. The first row pair's weights are issued before the staging loads.
3. **One barrier**, then a barrier-free loop. Each wave processes **two rows at once**, so both rows share every
   LDS activation read, and the next pair's weights are prefetched half by half.
4. **Bit-exactness:** per-lane block order (b = lane, lane+64), the t-inner FMA chain, the
   `shfl_xor 32` + `sum32` reduction and the fp32/bf16-RNE store are all unchanged. Only the source of the
   activation bytes changes, from global to LDS.

| kernel | VGPR | SGPR | LDS B | scratch | .text B | x4/wait | gate / audit | class |
|---|---|---|---|---|---|---|---|---|
| v3 (baseline) | 32 | 59 | 0 | 0 | 3,176 | 1.08 | PASS / FLAG | stream |
| **v4** | **62** | 77 | 30,720 | **0** | 16,180 | **3.43** | **PASS / PASS** | tiled (≤64) |

Why 62 VGPR is justified: LDS (2 × 30.7 KB per CU) already caps the kernel at 4 waves/SIMD, and 4 × 64 VGPR fits
exactly, so the extra registers cost no occupancy. The kernarg map check (56 B) passes. The 2 MUL32 sites are
one-time address setup outside the loop.

### Host

`ds41_woa_w4_steps` swaps only the compute packet, after the prep packet has been copied. The swap happens when all
of these hold:
- `vmds41::verify_woa_v4_on()`: on whenever a v3 wo_a path is armed; `VJ_DS41_VERIFY_WOA_V4=0` keeps v3;
- the step is plain `v3::kWoASymbol`, not the CSA-v2 or wide variants;
- `woa4::shape_ok(M, rows, dg)` (M 2..6, dg ≤ 4096) holds, and the symbol is bound.

It then sets `wg_x = 512` and `grid_x = wgs_per_group(rows, groups) × 512`.

`fold_woa` (macro_attn) folds only the **prep** packet and leaves the compute packet in place. The swap is therefore
independent of the macro fold. I checked `core/ds41_verify_macro.hpp:75-107`.

### CPU parity

`tests/test_ds41_verify_woa_v4_cpu.cpp`. **PASS, 19 cases, 0 mismatches**, against an independent
transliteration of v3.
- Shapes: M 2–6, fp32 and bf16 outputs, odd and tiny row counts, dg values that leave lanes empty, 1–600 WGs.
- Edge values: −0, subnormal and huge scales, inf/NaN overflow.
- Coverage: a write-exactly-once check.
- Negative controls (4): swapped block order, reversed reduction, unfused mul+add, one flipped activation code.
  All detected.
- NaN outputs stay NaN, but the payload bits are not compared (v3 does not pin them either).

### Projection

Compute is about 7.3–7.8 µs, which hides under the 9.9 µs HBM floor; with ramp and tail that gives **12–15 µs/call**,
against 48.6 µs live. Over 40 calls that saves **−1.34 to −1.46 ms**.

Risks:
- At lower sustained clocks (~1.4 GHz) the ALU share grows, putting it at ~15–16 µs.
- M=4 pays ~+50% compute, because all M run the 6-token code. The live verify is M=6.

## 5. macro_attn (`vj_verify_macro_attn`)

<<ATTN>>

## 6. ar_post_v5: why there is no kernel change, and the fused-push design

### What it is

40 tiles × 256 threads. Each tile packs its 128-column slice of the [M, 5120] FP32 partial to FP16. For M=6 that is
61,440 B per peer, and **184 KB out and 184 KB in per rank per call**. The tile then:
1. pushes non-temporally to 3 peers;
2. publishes a BAR0 flag and waits for the 3 peers;
3. reduces the 3 received planes (in the fixed order the Mega/MoE replays expect);
4. applies the 4-plane HC post update.

### Where the time goes

53.4 µs per call. The kernel's own ALU and HBM work is under 2 µs, and the push is already fully coalesced: 16 B
per lane, with 16 lanes covering one 256 B row. The rest is:
- PCIe payload: at ~6–12 GB/s of effective P2P write bandwidth, 184 KB takes 15–30 µs.
- Cross-rank skew: every rank waits for the slowest peer's preceding wo_b GEMV.
- Launch serialization: the push cannot start until the wo_b kernel has fully retired.

None of this is kernel code that can be tightened offline. A rewrite of the kernel body would not move the number.

### Proposal (not implemented; it needs host and protocol work plus a GPU A/B)

Fuse the FP16 wire push into the **wo_b GEMV epilogue** (dense_v6 W4A4), so the 184 KB leaves while the GEMV is
still streaming. `ar_post` then only publishes, waits and consumes. This hides the launch gap and most of the
payload time behind the 16–18 µs GEMV.

- **Kernarg.** Add a `DualArgs`+ variant carrying `epoch`, `me`, `peer_rx[3]` (+32 B), as a separate symbol
  `vj_verify_dense_v6_m6_w4a4_push`.
- **Store shape.** Pair adjacent rows inside the wave with one more `ds_swizzle` step, so that each 8-row group
  writes 16 contiguous bytes per token.
  - **Caveat:** that is 16 B TLPs instead of today's 256 B rows. PCIe efficiency drops to roughly 40% for those
    writes.
  - The better shape restages the 32 × 6 tile in LDS (768 B) and writes one 64 B segment per token per WG.
- **Bank safety.** The wire bank is selected by `epoch & 1`. A peer reads bank e only after our publish for e. We
  write bank e+2 only after our own publish/wait for e+1 has returned. That proves every peer has finished e+1,
  and so finished e. This is the same argument the existing push relies on, so no extra flag is needed.
- **Expected effect:** −0.6 to −1.0 ms over 40 calls, hiding ~15–25 µs per call. It depends on link width and skew,
  and it must be A/B measured.
- **Alternative:** reduce-scatter + all-gather would halve the PCIe bytes, at the cost of an extra synchronisation
  round and a different reduction order. It is **not** bit-compatible with the current Mega/MoE replays.

## 7. Projected total

<<TOTAL>>

## 8. Patch: `verify_trunk_crush.patch`

Built against the current repo working tree (branch feat/ds41-1214-v25, HEAD df41fc7 plus unstaged changes).
`git apply --check` against `/srv/dev-bulk/vj-ds41-swarm/repo` is clean.

Astra's `verify_router_hc_crush.patch` is already in that working tree (`git apply --check -R` passes) and touches
no file this patch touches.

| file | change |
|---|---|
| `ops/kernels/vj_ds41_verify_dense_v6.{hpp,hip}` | new kernel |
| `ops/kernels/vj_ds41_verify_macro_chain6.hpp`, `vj_ds41_verify_macro_chain.hip` | M=6 fast path, shared epilogue |
| `ops/kernels/vj_ds41_verify_woa_v4.{hip,hpp,kernargs}` | new wo_a compute kernel (§4) |
| `core/vm_ds41_dispatch.{hpp,cpp}` | `verify_dense_v6_on()`: on under SOL v2, `VJ_DS41_VERIFY_DENSE_V6=0` reverts to v5; `verify_woa_v4_on()`: on with any v3 wo_a path, `VJ_DS41_VERIFY_WOA_V4=0` keeps v3 |
| `core/ds41_dispatch_hot.cpp` | `push_sol`: after the optional quant prep, M 5..6 and `vjdv6::supported(a)` and the symbol is bound → v6; otherwise v5. `ds41_woa_w4_steps`: swap the v3 compute packet for v4 (§4) |
| `core/vm_engine.cpp` | load `vj_ds41_verify_dense_v6.hsaco` and `require` both symbols when enabled; load `vj_ds41_verify_woa_v4.hsaco` and bind its symbol when enabled (an unbound symbol falls back to v3) |
| `cmake/hsaco_manifest.cmake` | `vj_hsaco_register(vj_ds41_verify_dense_v6 … FLAGS -mllvm -disable-machine-licm)`, `vj_hsaco_register(vj_ds41_verify_woa_v4 …)` (no flags) |
| `ops/kernels/hsaco_gates.txt` | `vj_verify_dense_v6_m6_w4a8 tiled`, `vj_verify_dense_v6_m6_w4a4 stream`, `vj_woa_w4_verify_v4 tiled` (unlisted kernels fail the loader; `check.sh` checks each VGPR against its class) |
| `CMakeLists.txt`, `tests/` | the three CPU parity tests |
| `release/docs/CLI_REFERENCE.md` | rows for `VJ_DS41_VERIFY_DENSE_V6` and `VJ_DS41_VERIFY_WOA_V4` |

Notes:
- The template-cache key does not include the v6 toggle. That is the same as the other env toggles, which are
  process constants.
- `check.sh` applies the patch to a fresh overlay copy, then confirms:
  - both tests build with `-std=c++17 -Wall -Wextra -Wpedantic` and pass;
  - `ds41_dispatch_hot.cpp`, `vm_engine.cpp` and `vm_ds41_dispatch.cpp` pass `-fsyntax-only` with the build-gpu
    flags (the only warnings come from existing code);
  - the hsacos built from the overlay with the manifest flags are byte-identical to `hsaco/`.

## 9. How to validate on GPU (not done here)

1. Build and run the two new ctest entries, then `ninja hsaco_vj_ds41_verify_dense_v6 hsaco_vj_ds41_verify_macro_chain`.
2. Run the 40L VERIFY_MRI at M=6 three ways, each through `gpuq run`:
   - the default;
   - `VJ_DS41_VERIFY_DENSE_V6=0`;
   - with the baseline `vj_ds41_verify_macro_chain.hsaco` restored from `base/`.

   Compare the per-kernel µs and confirm accept-rate parity. The kernels are bit-exact, so token streams must be
   identical.
3. If dense_v6 W4A8 lands below its projection, try depth 4 for A8 (`-DVJ_DV6_DEPTH_A8=4`).
   - That variant gates at 48 VGPR, 0 scratch, PASS (`tmp/var/a8d4_a4d6.hsaco`).
   - The macro must be set for **both** the host build and the hsaco, because `vjdv6::supported()` uses the same
     depth. If they disagree, the host could accept a K that the device's own guard rejects; the kernel would then
     return without writing.
