# W70: AQL launch collapse and hidden overhead, DS41-Flash Raw M=1 decode on 3× MI50

Base: repo HEAD `adbe687` (clean when the work started). Everything was done offline: CPU, compilers and python only. Nothing touched `/dev/kfd` or gpuq, and nothing was written to `repo/`.
Settings audited: 24/16/24 attention shard, SKIP_IDX_SHORT=1, RAW_WOB_MEGA_FUSE, RAW_CSA_WOA_FUSE, RAW_IDX_FUSE, RAW_FAST_REPLAY, VJ_VRAM_KERNARG=1, PEER_BAR_P2P transport. Baseline is ≈91 tok/s = 10.99 ms/tok with 279 dispatches per token; the HBM2 + 80× BAR0 floor is ≈5.2 ms.

## 0. Bottom line

| # | Lever | Status | Launch Δ | Est. ms/tok | Confidence |
|---|---|---|---|---|---|
| P1 | AGENT instead of SYSTEM fences on audited UC-mailbox BAR0 packets (`VJ_AQL_RAW_BAR0_AGENT=1`) | **Patch staged, builds, CPU-tested** | 0 | **0.12 – 0.30** | medium (bench calibrates the per-packet premium) |
| P2 | Remove the 2 Engram slice drains: one submission, CP-gated with BARRIER_AND dep_signal | design | 0 (−2 host round trips) | 0.04 – 0.08 | medium; **measure first** with the new `slice_gap_ms` field |
| P3 | Token-boundary pipelining (device-side token seed, double-buffered prebaked entry) | design | 0 | 0.05 – 0.12 | low-medium |
| P4 | Compressor tail collapse: C3–C8 → 1 kernel; private split-K scratch so C1/C2 overlap T2 | design | −20 | 0.15 – 0.19 | medium |
| P5 | Early launch: C2 done-line chaining (barrier=0 + in-kernel wait/arrive) on the ~240 trunk edges | **bench staged** (kernel + host tool, strict gate PASS) | 0 (gaps hidden) | 0.24 – 0.32 without P1; **0.6 – 1.0 with P1** | low until `vj_w70_chain_bench` D/E-vs-A numbers exist |
| — | DUAL_CHAIN_FUSE row limit for 24-head ranks | **being done in another lane right now** (uncommitted `rows <= 384*32` edit in repo, 14:20) | −40 | (that lane's number) | — |

Honest summary:
- **The ≥0.80 ms/tok target is reachable only with P5 on top of P1.** No safe header-bit-only change gets there.
- **P1 is the safe, staged, default-off first step.** It also unblocks P5 on BAR0 edges.
- **P2 to P4 add ≈0.25–0.4 ms of mostly host and launch-count work.**

The full stack P1+P2+P4+P5 lands at roughly 0.9–1.5 ms/tok (≈10.99 → 9.5–10.1 ms, 99–105 tok/s). That range depends on one microbench number: how much of the ~2.2–3 µs per-edge gap an in-kernel done-line hides on gfx906.

## 1. The 279 live dispatches

Full ordered list, per-layer template, sibling/independence analysis and slice map: [`inventory/DISPATCH_INVENTORY.md`](inventory/DISPATCH_INVENTORY.md).
Logical TokenPlan dump (599 logical launches before raw fusion): `plan_dump/plan_v67.tsv`, produced by `tools/plan_dump.cpp`; adjacency audit in `plan_dump/audit_plan_v67.txt`.

- **Per layer (40×):**
  - T1 `sol_dual`
  - T2 `sol_chain`
  - T3 `sol_csa_woa`
  - T4 `raw_wob_mega` — **BAR0, SYSTEM**
  - T5 `raw_gu`
  - T6 `k7_down` — **BAR0, SYSTEM**
- **Compressor layers 2/8/14/20:** extra C1–C8 = comp_kv, comp_gate (not on L20), pool, quant_aux, gemv_b_ultra, rms_quant, fp4(ikn), fp4(cln). C8 is the only barrier=0 packet.
- **Engram layers 1/14:** E1 engram gemv, E2 `engram_gather` (**BAR0, SYSTEM**), E3 engram.
- **Tail:** `hc_pre`, `head` (**BAR0 tropical, SYSTEM**).
- **Total:** 40·6 + 2·3 + 3·8 + 7 + 2 = **279**. Each token adds 3 slice-copy/seed/result packets and 3 S/S BARRIER_AND completions, for 284 dispatch packets + 3 barrier packets.
- **Slices (Engram cuts):** slice 0 = 8 dispatches, slice 1 = 98, slice 2 = 178. **Every cut is a full 3-GPU drain plus a host round trip.**

## 2. Fences and the BARRIER bit: what actually runs

Header layout: type [7:0], barrier bit 8, acquire [10:9], release [12:11].
Promoted path: `stage_raw_prebaked → submit_prebaked_impl(raw_fast_fences) → prebaked_raw_fast_headers → assign_aql_raw_fast_fences`.

- **BARRIER bit:** set on **275 of 279** dispatches. The 4 exceptions are the C8 `fp4(cln)` siblings (`independent_fp4`, `chain_wait == kDirectNoBarrier`). Barrier is also forced on packet 0, on every system collective, and on the packet after it. So yes, every packet is serialized, including between data-independent dispatches; §(a) of the inventory lists the independent pairs. Clearing the bit needs a real VA-interval check, because the vmflow interval allocator aliases arena bytes between launches.
- **Scopes:** **83 dispatches are SYSTEM/SYSTEM** (40 wob_mega + 40 k7_down + 2 engram_gather + 1 head). The other 196 are AGENT/AGENT, and NONE never occurs. Each slice ends with a SYSTEM/SYSTEM BARRIER_AND.
- **Why `VJ_AQL_ACQ_NONE=1` gave 0 gain and `VJ_AQL_RELEASE_NONE=1` was rejected:**
  1. `assign_aql_raw_fast_fences` **never reads `AqlFenceOptions`**. On the promoted Raw path, `VJ_AQL_ACQ_NONE`, `VJ_AQL_RELEASE_NONE` and `VJ_AQL_ACQ_NONE_BAR0` are no-ops. Patch 0001 now prints a one-time WARNING when they are set on this path.
  2. W33 measured them on the old 597-dispatch path (`assign_aql_batch_fences`, 162 SYSTEM / 0 AGENT / 435 NONE): 65.93 vs 66.15 tok/s. Those toggles only move **AGENT→NONE**. On gfx906, an AGENT release is a no-op and an AGENT acquire is only an L1/K$/I$ invalidate, a few hundred ns that overlaps the CP's own launch latency. **The expensive operations are the SYSTEM ones**: an L2 writeback plus a full L2 invalidate on the critical path. No toggle ever removed those.
  3. RELEASE_NONE was rightly rejected. Without an end-of-kernel release, the next packet has no guarantee of seeing the stores. On gfx9 the hardware happens to be write-through to L2 for vector stores, but SQC/K$ users and any future NC mapping break that.

## 3. Host side: `submit_cached_prebaked` / `stage_raw_prebaked` / doorbells

Read from `kfd_runtime.cpp` (`submit_prebaked_impl` ~2904, `submit_group` ~3352) and `kfd_aql.hpp` (`aql_publish_packets`, `aql_flush_vram_writes`).

- **Kernarg patching:** in the reuse path, a memcmp of each spec's kernarg against the baked copy plus 4-byte word patches (epochs, positions, rope pointers). That is ≈25–30 KB compared per rank per token, ~2–4 µs of CPU, and it overlaps the GPU running the previous slice. **Not a lever.**
- **Ring write:** the cached packet image is copied with a header-invalidate-then-publish discipline. With VJ_VRAM_KERNARG=1, every publish pays `sfence + HDP flush + readback` (one MMIO round trip ≈1–2 µs). That is 3 slices × 3 ranks = 9 per token, ≈10–20 µs total, but mostly while GPUs are busy. The exception is the slice boundaries, where the GPUs are idle (→ P2).
- **Doorbells:** `submit_group` stages and publishes ranks **sequentially**. Rank 2's first packet starts ≈(stage+publish of ranks 0–1) after rank 0's. The BAR0 epoch protocol tolerates the skew, but the first BAR0 collective of each slice waits for the slowest rank: ≈5–10 µs per slice. A two-phase "stage all, then ring all doorbells back-to-back" variant already exists for the non-raw token path (`VJ_SUBMIT_HEAD`); the raw group path could do the same. That is ~10–25 µs/tok, folded into P2/P3.
- **Slice drains (the real host cost):** `EngramStage::run` does `submit(i); read(i); wait(); publish(i)`. `submit_group` requires an idle queue (`completion_sig == 0`), so each of the 2 cuts costs CP drain + signal poll wake + engram publish + stage + doorbell + CP fetch of packet 0 + ramp of a small first kernel. My estimate is **20–40 µs per cut** with all 3 GPUs idle.
  - Patch 0001 adds `slice_gap_ms` / `slice_gaps` to the `[ds41-raw-mri]` line (`VJ_DS41_RAW_HOST_MRI=1`), so this is measured, not assumed. It records wait-return → next-submit.
  - The same bubble exists at the token boundary (→ P3).

## 4. Staged patches

| File | Content |
|---|---|
| `patches/0001-raw-bar0-agent-fence-report-slice-gap-mri.patch` | P1 toggle (default off), `bar0_uc` audit bit plumbing, `VJ_AQL_FENCE_REPORT=1` per-chunk fence census, no-op-toggle warning, slice-gap MRI, CPU unit test + CMake |
| `patches/0002-fence-and-chain-microbenches.patch` | `vj_aql_fence_bench` SYSTEM + dirty-L2 modes; new `ops/kernels/vj_w70_chain.hip` + `tools/vj_w70_chain_bench.cpp` (P5 calibration). Depends on 0001 (CMakeLists hunk). |
| `patches/w70_all.patch` | 0001 + 0002 concatenated |

- **Applying:** `cd repo && patch -p1 < .../w70_all.patch`. Verified with `--dry-run` against a clean `git archive adbe687`.
- **Repo is moving:** another lane has **uncommitted** edits in `repo/` (from 14:19): `VJ_AQL_RAW_BAR0_ACQ_AGENT`, the DUAL_CHAIN 24-head fix, and BF16 seed.
  - Against that dirty tree, exactly one hunk conflicts: the scope loop of `assign_aql_raw_fast_fences`. Merge rule: `sc_acq = sc && !(bar0_agent && agent_ok[i]) && !bar0_acq_agent; sc_rel = sc && !(bar0_agent && agent_ok[i])`.
  - **Their toggle has no UC audit.** It downgrades the acquire of *every* system collective, including on the arena+share NC fallback. It should be gated the same way (`bar0_uc`) before promotion.
- **Staged tree and build:** `src/` holds the patched tree and `build/` the Release gfx906 build (`ninja vegajet` + tests + benches: rc=0, no new warnings; logs `logs/build*.log`). `build/hsaco_w70/vj_w70_chain.hsaco` is built by `scripts/build_w70_chain_hsaco.sh` and passes the strict gate (step kernel 10 VGPR / 28 SGPR / 0 LDS / 0 scratch, 660 B).
- **CPU tests** (bwrap sandbox, no `/dev/kfd`; `logs/cpu_tests*.log`): `test_w70_raw_bar0_agent_cpu`, `test_ds41_raw_fast_replay_cpu`, `test_kfd_aql_fences` and `test_ds41_aql_fences` all PASS, with and without `VJ_AQL_RAW_BAR0_AGENT=1`.
  - The new test models the exact 279-dispatch / 83-collective token.
  - Default headers are byte-identical to the `adbe687` policy.
  - Toggle on: 0 SYSTEM dispatch fences, every barrier bit and packet type unchanged, 4 barrier-free packets.
  - One collective without the audit bit stays SYSTEM/SYSTEM (fail-closed).
  - The VRAM_KERNARG=2 packet-0 SYSTEM acquire is kept.
  - `operator==` distinguishes `bar0_uc`, so a cached template can't cross policies.
  - The completion packet stays S/S.

### What patch 0001 changes, exactly

- **`TokenLaunch::bar0_uc` / `AqlPrebakedDispatch::bar0_uc` / `RankState::rx_uc`:**
  - `rx_uc = true` only when the rank's rx/flag came from `peer_buffers()` (the KFD P2P mailbox).
  - `tl.bar0_uc = standalone_bar0 && rx_uc`.
  - In `build_prebaked_specs`: `sp.bar0_uc = system_collective && bar0_collective && bar0_uc && transport == PeerBarP2P`.
  - `bar0_uc` is part of the prebaked shape signature.
- **`assign_aql_raw_fast_fences(..., agent_ok, bar0_agent)`:** `sc = sys_coll[i] && !(bar0_agent && agent_ok[i])` decides scope only. **The barrier forcing loop is untouched**, and so is preflight (`check_bar0_batch_safety` still sees `system_collective=1` and the epoch stream).
- **`prebaked_raw_fast_headers(..., bar0_agent = aql_raw_bar0_agent_enabled(), barrier_free*)`:** the only other caller (`tests/test_ds41_raw_fast_replay_cpu.cpp:79`) uses the defaults and is unchanged.
- **`VJ_AQL_FENCE_REPORT=1`:** prints `[vegajet::kfd] fence-report rank=… raw base off packets barrier0 acq S/A/N rel S/A/N bar0_uc bar0_agent` once per baked chunk. This is the runtime proof of how many packets were audited UC and downgraded.

## 5. P1 safety proof (zero BAR0 / coherency hazards)

Claim: for a packet with `bar0_uc = 1`, replacing SYSTEM/SYSTEM with AGENT/AGENT changes no value observed by any agent. Each edge is covered below.

1. **Peer ↔ this GPU (the mailbox):**
   - The payload BO is `VRAM|PUBLIC|COHERENT` and the flag BO is `COHERENT|UNCACHED` (`setup_allreduce_mailbox`).
   - On GC 9.4.0 / Vega20, `gmc_v9_0_get_coherence_flags` (default branch, checked in `lanes/w41c…/gmc_v9_0.c`) maps `uncached || coherent → MTYPE_UC` for local and remote VRAM alike, on every GPU's mapping. **No L2 ever holds a mailbox line**, so an L2 writeback or invalidate at packet start or end cannot change what is read from it.
   - The exchange also happens **inside** the kernel, under `vj_bar0_direct_push.hiph` R1–R3:
     - payload `glc slc` stores;
     - every wave `vmcnt(0)`, then `__syncthreads`, then the leader `vmcnt(0)` + `__threadfence_system`, then the flag store;
     - the receiver polls nontemporally, then `buffer_wbinvl1_vol`.
   - A packet-boundary fence is ordered neither before the sender's payload nor after the receiver's poll, so it never contributed to this edge.
2. **This GPU, producer → consumer (k7_down → next T1, wob_mega → raw_gu, …):** single agent, one shared L2. AGENT release (end-of-kernel `vmcnt(0)`) plus AGENT acquire (L1/K$ invalidate) is exactly the guarantee used by the 196 ordinary edges today. Barrier bits are unchanged, so ordering is unchanged.
3. **Host ↔ GPU:**
   - The engram rows and step inputs enter at slice start through packet 0 (the copy kernel), which was AGENT before and is still AGENT.
   - The slice-closing BARRIER_AND stays **SYSTEM/SYSTEM**, which keeps the GPU→host edge (result readback) and the L2 invalidate before the next host write.
   - VRAM kernargs (VJ_VRAM_KERNARG=1) are UC. With =2 (NC), the packet-0 SYSTEM acquire is kept.
4. **Fail-closed:**
   - If the mailbox fell back to arena + share (NC, L2-cacheable), `rx_uc = false` and the packet keeps SYSTEM.
   - If the transport isn't PEER_BAR_P2P, the toggle is a no-op.
   - A system collective without `bar0_collective` (a pure WO-B producer half, if ever unfused) keeps SYSTEM.
5. **Template cache:** `bar0_uc` is in `operator==` / `prebaked_spec_shape_equal`, and the toggle is process-static. A cached ring image can never carry the other policy.

Expected: 83 packets downgraded (fence report `bar0_uc=83`); fewer if any launch isn't audited. **Estimate:**
- 83 × (1.5–3.5 µs) = **0.12–0.29 ms/tok**. That is an L2 invalidate plus writeback on a 4 MiB L2, plus the cold-L2 refill of the next kernel's small reused tensors.
- The calibration came from `WOB_MEGA_SPLIT` (+0.19 ms for +40 SYSTEM launches, which also includes 40 launch gaps).
- `vj_aql_fence_bench` `sys_every=3 dirty=1` vs `sys_every=0 dirty=1` measures it directly: Δ/200 per packet × 83.

## 6. Designs not staged as code (with their safety conditions)

### P2: CP-gated Engram slices (≈0.04–0.08 ms)
- **Change:** submit the whole token at once. Replace each cut with a `BARRIER_AND` whose `dep_signal[0]` is a per-slice host signal (SYSTEM/SYSTEM, as today). The host decodes the rows, writes them, flushes HDP, then sets the signal. The GPU waits in the CP, not in a drain-plus-resubmit.
- **Conditions:**
  - Disjoint per-slice staging regions; the copy kernargs for slices 1 and 2 become static.
  - `submit_group`'s idle-queue precondition is relaxed only for this window.
  - The completion signal moves to the last barrier.
- **Gain:** removes 2 × (drain + signal wake + stage + doorbell + CP refetch). Measure `slice_gap_ms` first; the gain is roughly `slice_gap_ms − (host write time)`.

### P3: token-boundary pipelining (≈0.05–0.12 ms)
- **Change:** the token id/position seed is read on-device from a ring slot that the host fills for token t+1 while t runs. Two prebaked entries alternate. Token t+1's slice 0 is published behind token t's completion barrier.
- **Condition:** the argmax → next-token edge must stay on-device (head writes the token into the seed slot). Otherwise there is nothing to overlap.

### P4: compressor tail collapse (≈0.15–0.19 ms, −20 launches)
- C3 pool (1 WG), C4 quant_aux (1 WG), C6 rms_quant, and the cln/ikn rope RMW that currently lives in T2 `sol_chain`, plus C7/C8 fp4, all go into **one** small kernel. These are latency-bound 1–few-WG launches (10–15 µs live each).
- Give C1/C2 private split-K scratch so they can run barrier=0 beside T2.
- **Do not repeat KV_COMP_FUSE** (whole-compressor 60-WG fusion, measured slower). The point is to fuse only the serial 1-WG tail, not the bandwidth GEMVs.

### P5: early launch / done-line chaining (ceiling ≈0.6–1.0 ms with P1)
- **Mechanism already exists as C2:** `VJ_AQL_CHAIN`, `TokenLaunch::chain_done/chain_wait`, `kChainPolicyWait/Arrive`, but **only for hy4 straight VM kernels**. The DS41 Raw trunk kernels are `direct_kernarg` and never link.
- **Extension:**
  - Each trunk kernel gets a `chain` field in its direct kernarg struct (done VA, wait VA, target).
  - The producer arrives after a release/agent fence.
  - The consumer issues its **independent weight stream first**, then waits (acquire/agent + `buffer_wbinvl1_vol` on every wave), then reads activations.
  - Packets become barrier=0.
- **Deadlock freedom:** the CP dispatches all WGs of packet k before any WG of k+1, so a spinning consumer never blocks its producer's WGs. Waits point only backwards.
- **Hazards to handle per edge:**
  - (a) WAR on aliased arena intervals: the consumer must not *write* before its wait, and only the weight stream may precede it.
  - (b) Data read through **scalar** loads (`s_load` of uniform `const __restrict__` pointers) stays in K$. The in-kernel agent acquire does **not** invalidate K$ (verified in the ISA of `vj_w70_chain.hsaco`: only `buffer_wbinvl1_vol` is emitted). Such consumers need `s_dcache_inv` after the wait, or vector loads.
  - (c) BAR0 edges need P1 first. A SYSTEM-fenced packet with barrier=0 would be wrong, and the CP would serialize it anyway.
  - (d) Profile/X-ray modes keep barrier=1.
- **Calibration:** `build/vj_w70_chain_bench` runs 279 dependent steps in modes A (barrier=1 AGENT), B (83 SYSTEM), C (all SYSTEM), D (barrier=0 + done-line) and E (D + weight prefetch before the wait), over two shapes, with exact uint32 parity against a host simulation.
  - Per-edge saving = (A − D)/279.
  - Projected gain ≈ that × ~240 trunk edges, plus (A − E) for weight-overlap headroom.
  - If D ≥ A on gfx906, drop P5.

## 7. Silicon validation plan (for the owner, under gpuq; nothing below was run)

1. Build: apply `w70_all.patch`, then `ninja vegajet vj_aql_fence_bench vj_w70_chain_bench`; run `scripts/build_w70_chain_hsaco.sh <hsaco_dir>`.
2. Census, no behaviour change: `VJ_AQL_FENCE_REPORT=1 VJ_DS41_RAW_HOST_MRI=1` on the standard 128-token decode. Expect `acq S=83` on the raw lines and `bar0_uc=83`; record `slice_gap_ms`.
3. P1 A/B: same run with `VJ_AQL_RAW_BAR0_AGENT=1`.
   - Required: bit-identical token stream / logits sha vs baseline across ≥2 seeds and ≥512 tokens (it crosses pos 512, where the idx path changes).
   - Fence report must show `acq S=0` on dispatches.
   - Then ms/tok at 3× N runs.
4. Microbenches on card 0 only (`gpuq run --cards 1 …`):
   - `vj_aql_fence_bench --run-gpu <hsaco>` (SYSTEM premium per packet);
   - `vj_w70_chain_bench --run-gpu <hsaco_w70>` (P5 go/no-go; any `parity=MISMATCH` aborts).
5. Promote P1 only after step 3 passes. Gate P2–P5 work on the measured `slice_gap_ms` and chain-bench numbers.

## 8. Dead ends (do not retry)

| Dead end | Why |
|---|---|
| `VJ_AQL_RELEASE_NONE` | Unsafe; see §2. |
| `VJ_AQL_ACQ_NONE*` on the Raw path | No-op by construction. |
| >40 BAR0 tiles | Measured dead end. |
| VRAM AQL ring | Measured dead end. |
| KV_COMP_FUSE whole-compressor fusion | Slower (87.51 tok/s). |
| W58A gu+down fusion | Spill. |
| W59_MAIL −40 launches | Neutral. |
| WOB_MEGA_SPLIT | +0.19 ms. |
| Clearing barrier bits on "independent-looking" pairs without VA-interval proof | The vmflow allocator aliases arena bytes across launches. |
