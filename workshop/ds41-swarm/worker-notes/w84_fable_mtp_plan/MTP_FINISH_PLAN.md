# MTP FINISH PLAN — Stage 2 (3x MI50 gfx906, TP=3, bit-exact)

Basis: live 40L telemetry of 2026-12-19 plus 3 read-only greps in `repo/` (file names only; no code was read
in depth, so every root-cause statement below is a hypothesis until the owning worker proves it).

## 0. Three facts that reorder everything

1. **MTP is currently a regression on hard prose.** P_RAW best = 81.67 tok/s; the protected raw M=1 spine is
   106.71. Zero-flag defaults ship a 23% slowdown on that prompt class. Break-even today (M=3, ~24.9 ms/step)
   needs E > 1.65; measured E is 0.97-1.10.
2. **The fixed cost per verify step is the enemy, not the per-token cost.** Fit of unstamped GPU time:
   `gpu(M) ≈ 12.7 + 1.9·M ms` (M=4: 20.3, M=6: 24.1). `pmc_gu+pmc_down` (the HBM2-floor part) scale with M;
   `macro_router`, `ar_post`, `combine`, `pmc_pre6`, `pmc_hc6`, `macro_chain` do not move between M=4 and M=6
   (8.4 ms flat). That flat block is what kills low-E prose.
3. **Step-time bookkeeping does not close.** tok/step ÷ tok/s gives 29.12 ms for P_CODE p_min=0, but
   ver+ds = 30.48 ms. The earlier "E=2.67 → 102.53 tok/s at ver=22.53" implies 35.8 ms/step, which is
   impossible at today's cost (should be ~145 tok/s). Treat that number as stale; re-measure before quoting.

## 1. Honest physics ceiling

Cost model after all levers in §2 land (realistic / stretch):
`ver(M) ≈ 9.3 + 1.75·M` / `7.6 + 1.7·M` ms (includes 0.8 / 0.6 ms host glue, gather = 0);
`ds ≈ 1.7` / `1.5` ms. tok/s = (E+1) / (ver(M) + ds). Suffix steps pay no ds.

| Workload | M | Today | Realistic floor | Stretch floor | Target | Verdict |
|---|---|---|---|---|---|---|
| P_RAW, E=1.1 | 3 | 81.7 (raw: 106.7) | **~125** (16.3 ms) | ~145 (14.2 ms) | ~200 | Unreachable. 200 needs 10.5 ms/step; raw M=1 alone is 9.37 ms/tok. Floor claim: 125-145. |
| P_RAW, E=2.67 | 5 | ~145 (modelled) | **~186** (19.8 ms) | ~209 (17.6 ms) | ~200 | Reachable only at stretch. |
| P_CODE, E=3.57 | 6 | 156.9 | **~213** (21.5 ms) | ~237 (19.3 ms) | 250-300 | Short. 250 needs E ≥ 4.4 (realistic) or ≥ 3.8 (stretch); 300 needs E ≥ 5.5. |
| Suffix, E=8 | 12 | ~243 (modelled) | **~297** (30.3 ms) | ~321 (28.0 ms) | 350-400 | Short at E=8. |
| Suffix, E=11 | 12 | ~324 (modelled) | **~396** | ~429 | 350-400 | Hit only at near-full acceptance (E ≥ 9.6). |

Consequences:
- Prose 200 and code 250+ are **acceptance problems, not kernel problems**, past the floor. Kernel work buys
  +35-50%; the rest must come from E (suffix splice on code identifiers, M=8-12 hybrid steps).
- The M=12 row is extrapolated from M=3..6; `pmc_gu12` is a separate kernel. **Take a fresh M=12 VERIFY_MRI
  before anyone commits to 350-400.** The 198.09 tok/s standalone result implies E≈6.3 at ~37 ms/step.
- Stage 2 exit wording should become: prose ≥ 125 (E≈1) / ≥ 185 (E≥2.6), code ≥ 210, repeat ≥ 300, never
  below 106.71.

## 2. Ranked levers (strict ROI = ms × coverage ÷ risk)

| # | Lever | Saving | Why this rank |
|---|---|---|---|
| 1 | **Cost-aware depth incl. k=0 raw fallback** | P_RAW 81.7 → ≥106.7 now | Policy only, lossless (greedy verify), no kernel. Removes the regression. |
| 2 | **Warm `gather_ms` bug** | 2.2-8.2 ms/step, every M | Largest single ms item; host-only. |
| 3 | **M=12 suffix unlock, zero-tax** | P_REPEAT 69 → 198 → ~300 | A config/governor bug hides an already-measured 2.9x. |
| 4 | **Fixed-cost macro family** (`macro_router` 2.23, `pmc_pre6` 1.23, `pmc_hc6` 1.07, `macro_chain` 0.92) | 5.45 → ~2.9 ms (-2.5) | M-independent, so it helps prose most. Router alone is 28x above its traffic floor. |
| 5 | **AR/combine merge + spin-free collapse** (`ar_post_v5` 2.22, `combine_v5` 0.98, 80 BAR0 ARs) | -1.0 to -1.4 ms | Replaces the ticket chain that lost 0.68 ms at M=3..4. |
| 6 | **woa + dense fusion** (`woa_v3` 2.02, `w4a8` 1.61, `w4a4` 0.89, `q8` 0.43, `quant` 0.36) | 5.3 → ~4.3 ms (-1.0) | Scales with M: worth more at M=6-12 than M=3. |
| 7 | **DSpark 2.74 → ~1.7 ms wall** (≤1.5 is stretch) | -1.0 ms/step | Only 4-5% of a code step; do last among kernels. |
| 8 | Host glue 1.33 → 0.8 ms; `dspark_tile_q8_wave` 0.445 ms single call in verify | -0.5 to -0.9 ms | Cheap tail; fold into lanes A and E. |

Lever 1 detail. Replace the `p_min` scalar (it helped P_RAW 69→82 but cost P_CODE 157→155) with
`k* = argmax_{k≥0} (1 + Σ_{j≤k} Π_{i≤j} p_i) / C(k)`, `C(0) = 9.37 ms`, `C(k) = ver(k+1) + ds(k)` from an
online per-M EMA of measured step time. `p_i` from `markov_conf`. k=0 means a raw M=1 step with no DSpark
launch. Add hysteresis (re-probe every N steps) so a prompt that turns easy is rediscovered.

Lever 2 hypotheses, in order. `core/engram_io.hpp:14` attributes spikes to NVMe O_DIRECT reads on *novel*
tokens, which cannot explain a warm repeat:
- (a) M=5 sits in a 7.59-7.79 ms band. That is deterministic CPU work, not I/O jitter: suspect a per-M slow
  path (sync copy of LRU hits, or a size class that misses the fast path).
- (b) LRU key contains something step-variant (slot, position, M), so warm rows miss.
- (c) Rejected draft tokens (E≈1 means ~4 of 5 slots are wrong) evict or bypass the LRU each step.
- (d) `VJ_DS41_VERIFY_ENGRAM_ASYNC` overlap is off by default, so gather is serial with the GPU.
Fix direction: zero-copy pinned hits, and prefetch draft-token rows during the ~2.7 ms DSpark window (the
ids are known before verify starts).

Lever 3 hypotheses: `VEGAJET_SPEC_CASCADE_MAX` defaults to `verify_max - 1` (`core/vm_engine.cpp:26165`), so
`VEGAJET_DS41_VERIFY=6` caps suffix K at 5; `K = min(draft, room)` at `:26478`; and
`AdaptiveSuffixGovernor` (`core/spec_cascade.cpp:79-106`) may have latched `enabled_=false`. Default must be
a 12-wide arena with per-step M (neural steps M≤6, suffix steps up to 12) and no DSpark launch on suffix steps.

**Banned:** atomic-ticket spin-wait chains (`VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1` stays off by default; +0.68 ms
at M=3..4). Collapse only by true fusion: one kernel, one launch, no cross-wave waiting.

## 3. Worker lanes (DeepSeek `--thinking high`, 6 parallel, disjoint files)

Shared rules for every lane:
- Offline only. No GPU runs, no `gpuq`. The integrator does all live A/B.
- Kernel gates: ≤ 40 VGPR, ≤ 12 KB LDS, ≤ 16 KB .text, 0 spills, 0 SYSTEM fences off BAR0, `reuse=1` warm.
  Prove with `tools/hsaco_audit.py` / `tools/hsaco_gate_main.cpp`. Exact CLI not verified here: read the tool first.
- Do **not** edit `ops/kernels/hsaco_gates.txt` or `CMakeLists.txt`; deliver the lines in the report, the
  integrator applies them. New kernels get new versioned names; old ones stay as the kill-switch fallback.
- Every change sits behind one env flag, default off, until the integrator's live A/B flips it.
- Report = diff, gate table, CPU parity result, dispatch-count delta, predicted ms. No prose victory laps.

### Lane A — Warm gather (host) | expected -2.2 to -8 ms/step
- Files: `core/engram_io.hpp`, the Engram gather function and `[ds41-verify-mri]` print in
  `core/vm_engine.cpp` (around `:188` and its caller only), `tests/test_ds41_verify_host_fast.cpp`.
- Change: first add per-step counters (LRU hits, misses, bytes read, bytes memcpy'd, sync vs async path) to
  the MRI line; prove which hypothesis (a-d) holds on a CPU replay of the warm prompt; then fix it. Add
  draft-token prefetch hook callable from the DSpark window.
- Pass: CPU test shows second pass of an identical step sequence does 0 NVMe reads and 0 row memcpy;
  gather CPU time ≤ 0.15 ms at M=3..6 and M=12 in the host-fast test; uploaded bytes byte-identical to today.
- Fail: any change to gathered bytes, any new allocation on the warm path, LRU budget above 8 GiB.

### Lane B — Fixed-cost macro family (kernels) | expected -2.5 ms/step
- Files: `ops/kernels/vj_ds41_verify_macro_router.hip`, `vj_ds41_verify_router_onepass.hip`,
  `vj_ds41_verify_macro_chain.hip`, `vj_ds41_verify_macro_chain6.hpp`, `vj_ds41_verify_hc_collapse_v2.hip`,
  `vj_ds41_verify_pmc.hpp/.abi`, `vj_ds41_verify_macro.hpp/.abi`.
- Change: (1) router: 55.8 us/call for 55.7 MB total is launch plus under-occupied waves, not bandwidth;
  finish the one-pass variant and fold it into the tail of the preceding kernel so 40 launches disappear.
  (2) fuse `pmc_pre6 + pmc_hc6` into one kernel (both flat in M, 57.6 us → target ≤ 36 us).
  (3) fold `macro_chain` into that kernel if VGPR allows; otherwise leave it.
- Pass: hardware gates; ≥ 80 fewer dispatches per M=6 step; CPU reference parity bit-exact for M=2..12 on
  existing verify CPU tests; route ids identical on a 10k-vector fuzz.
- Fail: any ticket/spin construct; LDS > 12 KB; router output order change.

### Lane C — woa + dense fusion (kernels) | expected -1.0 ms at M=6, more at M=12
- Files: `ops/kernels/vj_ds41_verify_woa_v3.hip`, `vj_ds41_verify_woa_v4.hip/.hpp/.kernargs`,
  `vj_ds41_verify_gu_woa_v3.hpp`, `vj_ds41_verify_macro_dense.hip`, `vj_ds41_verify_dense_fx.hpp`.
- Change: absorb `dense_v5_quant` (42x, 8.5 us, pure launch cost) and `dense_q8` into their consumer;
  merge `w4a8`+`w4a4` as independent tiles of one launch (tile fusion, no dependency between them);
  check whether `woa_v4` already supersedes `v3` and why it is not the default.
- Pass: hardware gates; ≥ 80 fewer dispatches; `tests/test_ds41_verify_m12_packets_cpu.cpp` and dense CPU
  parity bit-exact at M=2..12; no kernel above 6 waves/SIMD occupancy loss.
- Fail: fused kernel slower than the sum in the worker's own instruction/byte model at M=3.

### Lane D — AR/combine merge + spin-free collapse | expected -1.0 to -1.4 ms/step
- Files: `ops/kernels/vj_ds41_verify_ar_post_v5.hip`, `vj_ds41_verify_ar_post_split.hpp`,
  `vj_ds41_verify_compact.hip`, `vj_ds41_verify_macro_ar.hip`, `core/ds41_verify_collapse.hpp`,
  `core/ds41_dispatch_hot.cpp/.hpp`, `core/ds41_verify_compact.hpp`,
  `tests/test_ds41_verify_collapse_cpu.cpp`, `test_ds41_verify_ar_v5_cpu.cpp`, `test_ds41_verify_compact_cpu.cpp`.
- Change: one BAR0 AllReduce per layer instead of two (carry the combine payload in the `ar_post` packet);
  delete the atomic-ticket path or fence it behind its existing flag; collapse only statically fused packets.
  Trim `submit_ms` 0.60 → ≤ 0.35 by prebuilding the per-M packet list once.
- Pass: 40 ARs per step instead of 80 in the packet-list CPU test; AR payload bit-exact vs v5 across TP=3
  ranks; zero atomics/spin loops in any emitted kernel (grep gate on disassembly); hardware gates.
- Fail: SYSTEM fence on a non-BAR0 packet; any rank-order dependence in the merged AR.

### Lane E — DSpark 2.41 → ≤ 1.6 ms GPU, 54 → ≤ 26 dispatches | expected -1.0 ms/step
- Files: `ops/kernels/vj_dspark_straight.hip/.kernargs`, `vj_dspark_straight_abi.hpp`,
  `vj_dspark_straight_math.hpp`, `vj_dspark_markov_conf.hip/.kernargs`, `vj_ds41_dspark.hip/.kernargs`,
  `core/vm_dspark_straight.hpp`, `core/vm_lower_ds41.cpp`, `tests/test_ds41_dspark_e2e.cpp`.
- Change: `markov_conf` 5 calls → 1 batched (0.24 → 0.08); `qb_store` folded into `moe_down` (-0.15);
  `qkv_norm+qkv_dense+attention` fused (-0.12); `hc_post_ar+ob_hcpost` fused (-0.14); `hc_pre_fused` 6 → 3
  (-0.10); `router/f32_batch/tile_quant/lookup/hc_pre/woa_prep` folded into neighbours (-0.10). Move
  `dspark_tile_q8_wave` (0.445 ms, one call inside verify) out of the verify critical path or split it so it
  fills idle waves. Make `VJ_DS41_DSPARK_MARKOV_CONF=1` the default.
- Pass: hardware gates; draft token ids and conf values bit-identical on the e2e CPU test; dispatch count ≤ 26.
- Fail: any draft id change (it would silently change E and invalidate every A/B).

### Lane F — Depth governor + M=12 suffix cascade (policy) | P_RAW ≥ 106.7, P_REPEAT ≥ 300
- Files: `core/spec_cascade.hpp/.cpp`, `core/evict_controller.hpp`, `core/vm_engine.cpp` **only**
  `:26100-27410` (cascade loop) and `:10523-11630` (verify arena setup), `tests/test_spec_cascade.cpp`,
  `tests/test_ds41_defaults.cpp`, `tests/test_spec_replay.cpp`, `tools/certify_mtp_and_caching.py`.
- Change: implement lever 1 (`k*` with k=0 raw fallback, per-M cost EMA, hysteresis); zero-flag default
  arena M=12 with per-step M; suffix-only steps skip DSpark entirely; find why suffix did not trigger on
  P_REPEAT (cap, `room`, or governor latch) and fix the cause, not the symptom.
- Pass: replay test, fed the measured cost table, picks k=0 for the E≈1 trace and k=5 for the E=3.57 trace;
  simulated tok/s ≥ max(raw, best fixed p_min) on both; P_REPEAT trace yields K ≥ 10 suffix steps with zero
  flags; output token stream identical to greedy M=1 on all three traces; defaults test proves CLI and
  `vegajet serve` resolve the same values.
- Fail: any trace below 106.71 in simulation; M=12 arena changing memory fit at `VEGAJET_VRAM_ARENA_GIB=30.2`.

## 4. Integration order and live gates (integrator only)

1. F then A (host-only, no new kernels). Live: P_RAW ≥ 106.7, P_REPEAT ≥ 198, gather ≤ 0.2 ms warm.
2. Fresh **M=12 VERIFY_MRI** and re-fit `ver(M)`; correct §1 if the slope is not ~1.9 ms/M.
3. B, D, C, E one at a time. Each: bit-exact vs raw M=1 on all three prompts; A/B at M=3, 4, 6, 12
   (a win at M=6 that loses at M=3 is rejected, as with the ticket collapse); raw M=1 still ≥ 106.71
   on the 383-launch RawReplay; dispatch count and `reuse=1` confirmed in the MRI.
4. Flip defaults only after CLI and `vegajet serve` both reproduce the numbers with zero flags.

Kill criteria: if after A+B+D the M=3 step is still above 18 ms, stop kernel work on prose, declare the
~125 tok/s floor, and put the remaining effort into E on code (suffix splice) and M=12 suffix.
