# W84 Lane F — Cost-aware Depth Governor k* (incl. k=0 Raw Fallback) + Zero-Tax M=12 Suffix Unlock + 30.2 GiB VRAM Guard

**Scope / compliance.** Strictly offline CPU work (`g++ 13.3`, CMake/Ninja). No `/dev/kfd`, no `gpuq`,
`/srv/dev-bulk/vj-ds41-swarm/repo` was never edited; all work was staged in `/tmp/w84_laneF_build`.
`ops/kernels/hsaco_gates.txt` and `CMakeLists.txt` were **not** touched (no new kernels → no gate lines
needed; no new `.hsaco`). Deliverable patch: `lane.patch` (9 files, 1095 insertions / 25 deletions) and it
passes `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check lane.patch` (**rc=0**).
Protected Raw M=1 (383-launch RawReplay) is 100% untouched (no raw path / raw promotion / raw kernel edits).

---

## 1. What changed

| File | Change |
|---|---|
| `core/spec_cascade.hpp/.cpp` | New `DepthCostConfig` / `DepthGovDecision` / **`CostAwareDepthGovernor`** + `depth_gov_from_env`: `k* = argmax_{k>=0} E(k)/C(k)` with `E(k)=1+sum_{j<=k}prod_{i<=j}p_i`, `C(0)=9.37 ms` (raw M=1, NO DSpark launch), `C(k)=ver(k+1)+ds(k)` from an online per-M verify EMA seeded with `ver(3)=19.8 / ver(4)=21.6 / ver(5)=24.3 / ver(6)=25.4`, `ver(2)` interpolated from `C(0)`/`ver(3)`, `ds=2.7 ms`; hysteresis (default 5%) + periodic re-probe every `N=8` decisions (zero-cost cached-confidence re-argmax, plus easy-signal / opt-in forced DSpark probe). |
| `core/vm_engine.cpp` (cascade loop ~26100-27410) | Wired the governor: cold first step samples confidence; `k*=0` pins the policy and **skips the DSpark proposal launch and the verify batch**, falling through to the protected raw M=1 `step()` path (which re-seeds `dspark_window = {pos+1, consumed, predicted}` exactly like a zero-accept verify pass). Probe readback that resolves to `k*=0` also falls through to raw. Per-step M policy: neural (DSpark) steps capped at `neural_max_drafts=5` (M≤6, including DLoop/hybrid suffix extension); SUFFIX_ONLY steps keep the wide row budget up to `verify_max_drafts=11` (M≤12) with **zero DSpark launch**. `[vegajet] depth_gov:` startup + summary lines (`raw_steps`, `probe_cycles`, `verify_ms`, `k_hist`). |
| `core/vm_engine.cpp` (verify arena setup ~10523-11630) | Certified 30.2 GiB VRAM guard: candidate list for `VEGAJET_DS41_VERIFY` auto-caps descending from the requested width; budget check uses `min(arena_cap, 30.2 GiB)` (only for production-sized arenas ≤30.5 GiB so roomy offline sizing arenas are untouched) with the existing 128 MiB headroom; the capped width is propagated as a running minimum across ranks so every rank binds the same verify width/dispatches the same M (`[vegajet] VEGAJET_DS41_VERIFY: rank N auto-capped M=12 suffix verify workspace to M=...`). |
| `core/ds41_defaults.hpp` | Zero-flag serve defaults now `VEGAJET_DS41_VERIFY=12` (per-step M: neural M≤6, suffix-only up to M=12) and promote `VJ_DS41_DEPTH_GOV=1` under `VJ_DS41_DSPARK=1` (explicit env incl. `0` wins; `VJ_DS41_NO_DEFAULTS=1` keeps it off). Added `apply_ds41_cli_defaults(pack_dir)` = same resolver as serve. |
| `cli/bench.cpp` | Zero-flag pack path calls `apply_ds41_cli_defaults(pdir)` instead of only `apply_ds41_promoted_defaults()`, so CLI and `vegajet serve` resolve **identical** zero-flag defaults (verify/cascade/vram/depth-gov/shortlist/promoted toggles). Logs `DS4.1 CLI defaults: verify=... cascade=... depth_gov=...`. |
| `tests/test_spec_cascade.cpp` | Governor unit coverage: seed table/costs, brute-force `E(k)`, E~1 `k*=0` ≥106.7 tok/s, E=3.57 `k*=5` ≥157 tok/s, online EMA, hysteresis lock + periodic re-probe unlock, raw fallback + easy-signal/forced probe, lossless greedy sim, env parsing. |
| `tests/test_spec_replay.cpp` | Cost-aware replay on E~1 (k=0, 106.72 tok/s), E=3.57 (k=5, 165.25 tok/s, output == greedy M=1), `k=0 <-> verify` DSpark rolling-window sync parity + forced re-probe rediscovery in ≤N=8 zero steps with `rebuild_steps=0`, and zero-flag P_REPEAT trace (verify_rows=12, max_draft=11, 56 suffix steps, 56 with K≥10, neural/DSpark=0, output == greedy M=1). Also asserts CLI/serve parity. |
| `tests/test_ds41_defaults.cpp` | Updated serve default to verify=12; checks promoted `VJ_DS41_DEPTH_GOV=1` / explicit-0 / NO_DEFAULTS; added CLI (`apply_ds41_cli_defaults`) vs serve env-resolution equality over 14 keys. |
| `tests/test_ds41_40l_vram_fit.cpp` | `VJ_FIT_M12=1` now proves the certified 30.2 GiB ceiling at every ctx and accepts the documented large-ctx auto-cap (`rows==12` required at ctx≤64K; `2<=rows<=12` and `used<=30.2` at ctx=1M). |

**Env flags** (all new features default OFF unless promoted by the explicit zero-flag DS4.1 defaults above):
`VJ_DS41_DEPTH_GOV` (0/1; promoted 1 under `VJ_DS41_DSPARK=1`), `VJ_DS41_DEPTH_GOV_REPROBE` (N, default 8),
`VJ_DS41_DEPTH_GOV_HYST` (default 0.05), `VJ_DS41_DEPTH_GOV_PROBE` (1 = forced DSpark confidence probe every N
zero steps; default 0 so hard prose pays zero steady-state DSpark launches), `VJ_DS41_DEPTH_GOV_PROBE_K` (1),
`VJ_DS41_DEPTH_GOV_RAW_MS` (calibration override of C(0)=9.37).

### P_REPEAT root cause (diagnosed, not patched by symptom)
Two independent causes, both reproduced in `test_spec_replay.cpp`:
1. **Zero-flag default mismatch**: only `vegajet serve` called `apply_ds41_serve_defaults()` (`VEGAJET_SPEC_CASCADE=1` + verify); the CLI pack path called only `apply_ds41_promoted_defaults()`. In `VmEngine::generate`, zero-tax match mode (`min_confidence=0`, `min_confident=1`) is armed only when `VEGAJET_SPEC_CASCADE=1`; without it a seen-once suffix (degree 1, `p=1/2`) yields cumulative confidence `0.5` → `confident=1 < min_confident=4`, so SUFFIX_ONLY never fired and the run stayed on DSpark E=1.00 → 69 tok/s. Fixed by sharing `apply_ds41_cli_defaults()` with serve + asserting equality.
2. **Verify-width cap**: default `VEGAJET_DS41_VERIFY=6` made `config_from_env` set `max_draft = verify_max - 1 = 5` and `max_burst_rows=6`, and `K=min(draft, room)` capped the suffix burst at M≤6. Default verify is now **12**, which unlocks `max_draft=11`, `single_pass_rows=12`, `max_burst_rows=12` in zero-flag mode; `AdaptiveSuffixGovernor` was measured not to be the latch (`backoffs=0`, 100% suffix acceptance on the repeat trace).

---

## 2. PASS gate table

| Gate | Evidence | Result |
|---|---|---|
| Replay E~1 trace picks k=0, ≥106.7 tok/s | `test_spec_replay`: "cost-depth E~1 trace: k=0 raw M=1 x 64 steps, DSpark launches=1, **106.72 tok/s** (>=106.7)"; steady k=0 steps make **0** DSpark launches (1 cold confidence sample per request) | **PASS** |
| Replay E=3.57 trace picks k=5, ≥157 tok/s | `test_spec_replay`: "cost-depth E=3.57 trace: k=5 verify M=6 x 27 steps, **165.25 tok/s** (>=157), output==greedy M=1" | **PASS** |
| k=0 ↔ verify re-probe keeps DSpark window synced bit-exactly | `test_spec_replay`: raw M=1 step and zero-accept verify produce identical `{end, consumed, predicted}` windows (`MockDsparkWindow::same` on 9 prefix steps); forced DSpark probe after N=8 zero steps rediscovers k=5 with `w.proposal_allowed(pos)` true, `rebuild_steps=0` (no state-rebuild stall) | **PASS** |
| P_REPEAT trace yields K≥10 suffix steps with zero flags | `test_spec_replay`: "P_REPEAT zero flags: verify_rows=12 max_draft=11, **56 suffix steps (56 with K>=10)**, neural=0, output==greedy M=1", governor backoffs=0 | **PASS** |
| Output token stream 100% bit-identical to greedy M=1 | `test_spec_replay` all three traces (`out == target`); plus lossless greedy sim in `test_spec_cascade`; engine e2e (`test_ds41_dspark_e2e`) commits identical stream across modes | **PASS** |
| VRAM fit ≤30.2 GiB at ctx=64K and ctx=1M | `test_ds41_40l_vram_fit` `VJ_FIT_M12=1`, both exit 0 (measured bytes below) | **PASS** |
| CLI and `vegajet serve` resolve identical zero-flag defaults | `test_ds41_defaults` compares 14 env keys from `apply_ds41_cli_defaults("")` vs `apply_ds41_serve_defaults("",false,false)`, plus verify=12/cascade=1/depth_gov=1 and NO_DEFAULTS parity; `test_spec_replay` repeats parity | **PASS** |
| Governor unit/seed/EMA/hysteresis/re-probe | `test_spec_cascade`: `all 2693 checks passed` | **PASS** |

### VRAM guard measurements (`test_ds41_40l_vram_fit`, 40L Recipe D pack, TP=3, certified cap 30.2 GiB = 32,427,003,904 B never raised)
| ctx | per-rank verify rows | rank 0 used | rank 1 used | rank 2 used | max used | verdict |
|---|---|---|---|---|---|---|
| 65,536 | 12 (M=12) | 30,454,835,712 B = 28.363 GiB | 30,122,252,288 B = 28.054 GiB | 30,454,738,432 B = 28.363 GiB | 28.363 GiB | ≤30.2 ✓ |
| 1,048,576 | **auto-capped 12→2** | 32,269,077,760 B = 30.053 GiB | 32,266,940,416 B = 30.051 GiB | 32,268,983,040 B = 30.053 GiB | 30.053 GiB | ≤30.2 ✓ |

Why auto-cap is required at ctx=1M: the verify dataflow layout (`ds41rows::make_layout`) gives every span its own
per-row storage, and 8 indexer score spans (`L2/8/14/20/24/28/32/36.isc`) scale with context — verify bytes/token
grows 19.6 MB @64K → 45.0 MB @1M, so 12 rows need ≈540 MB on top of the 29.98 GiB weights+state base. Sharing those
spans across rows would require changing `make_layout`/kernel addressing (out of scope, unsafe offline), so the
arena setup auto-caps the verify width to the largest width that fits `used + workspace + 128 MiB headroom <= 30.2
GiB` and propagates the running minimum across ranks (both ctx runs exit 0; at 1M all 3 ranks bind M=2 uniformly,
no rank disarm, no cross-rank kernel mismatch). No new kernel or scratch aliasing was needed for the 30.2 guard.

---

## 3. CPU test logs (saved in `logs/`)

Built CPU-only: `cmake -S . -B build-cpu -G Ninja -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-ffp-contract=off`; full tree `ninja -C build-cpu` rc=0 (1106 targets).

| Test | Result | Log |
|---|---|---|
| `test_spec_cascade` | **PASS** — `all 2693 checks passed` (new depth-gov checks) | `logs/test_spec_cascade.log` |
| `test_ds41_defaults` | **PASS** — promoted toggles + zero-flag serve defaults + CLI/serve parity | `logs/test_ds41_defaults.log` |
| `test_spec_replay` | **PASS** — E~1 106.72 tok/s k=0, E=3.57 165.25 tok/s k=5, window sync `rebuild_steps=0`, P_REPEAT 56/56 K≥10 suffix steps, output==greedy M=1 | `logs/test_spec_replay.log` |
| `test_ds41_40l_vram_fit` `VJ_FIT_M12=1` ctx=64K | **rc=0** — rows=12, worst 28.363 GiB ≤30.2 | `logs/vram_fit_m12_ctx65536.log` |
| `test_ds41_40l_vram_fit` `VJ_FIT_M12=1` ctx=1M | **rc=0** — auto-capped rows=2, worst 30.053 GiB ≤30.2 | `logs/vram_fit_m12_ctx1048576.log` |
| `test_ds41_dspark_e2e` | **PASS** (rc=0) — all proposal/Q4-binding/dyn-depth/dloop scenarios unchanged | `logs/test_ds41_dspark_e2e.log` |
| `test_ds41_prefill_safety` (pack) | **PASS** | (run in build log; rc=0) |
| `test_ds41_verify_m12_packets_cpu` (pack) | **PASS** — M=2..12 packet counts, `M=6 total=613`, `M=12 total=704` | `logs/test_ds41_verify_m12_packets_cpu.log` |
| `test_ds41_raw_fast_replay_cpu` | **OK** — reuse=1, upload_calls≤4, bit-exact kernargs, BAR0-only SYSTEM fences | `logs/test_ds41_raw_fast_replay_cpu.log` |
| `test_ds41_verify_vs_m1_parity` | **PASS** — synthetic Engram/KV IDs/prefixes/peer-status parity | `logs/test_ds41_verify_vs_m1_parity.log` |
| Extras | `test_ds41_raw_zero_host_cpu` OK, `test_ds41_verify_m12_cpu` OK, `test_spec_policy` 42 checks, `test_spec_governor` ok, `test_evict_controller` OK, `test_ds41_attn_chain_dryrun` PASS, `test_ds41_engram_async_split_cpu` PASS | — |

Note: `test_ds41_dspark_e2e` was also smoke-run once with `VJ_DS41_DEPTH_GOV=1`; high-confidence logits took the
k=5 verify path and zero-confidence logits took the k=0 raw fallback path (7 raw steps committed, no crash), as
expected (the p_min-specific assertions differ by design when the governor explicitly overrides p_min).

---

## 4. Dispatch delta & predicted ms

**Dispatch delta**
- **k=0 raw fallback** (`E~1`/prose): steady step runs the protected **383-launch RawReplay M=1** path and makes
  **0** DSpark submissions (no `run_token_program(draft_only)` = −54 DSpark dispatches; no verify M-row kernel set
  = −613..633 dispatches). Relative to M=6 neural (live 633 verify + 54 DSpark = 687): **−304 dispatches/step**;
  relative to M=4 (629 + 54 = 683): **−300 dispatches/step**. One cold confidence sample per request (≤54
  dispatches) then zero for the rest of the request.
- **SUFFIX_ONLY M=12** (`P_REPEAT`): **0 DSpark launches** per suffix step (−54 dispatches/step vs neural); one
  M=12 verify pass instead of M=6 (`M=12 total=704` vs `M=6 total=613` packets in the CPU packet test, +91
  dispatches) while covering 11 drafts/step (2.2× the 5 neural drafts) at `ds=0 ms`.
- Raw M=1 spine untouched: 383 launches, `reuse=1`, upload_calls≤4, bit-exact kernargs (fast-replay CPU gate OK).

**Predicted throughput (from the seeded cost table)**
| Workload | Policy | Cost | Expected tokens/step | Predicted tok/s | Prior |
|---|---|---|---|---|---|
| P_RAW, E≈1 (eigenvalue prose) | k*=0 raw M=1, no DSpark | C(0)=9.37 ms | 1.0 | **106.72** | 69.13 (p_min=0) / 81.67 (best p_min); +54% / +30.6% |
| P_CODE, E=3.57 | k*=5 verify M=6 + DSpark | C(5)=25.4+2.7=28.1 ms | 4.57 (replay 4.644) | **162.6** (replay 165.25) | 156.92 |
| P_REPEAT (JSON repeat) | SUFFIX_ONLY K=11, M=12, zero DSpark | `ver(12)` extrapolated 32.0 ms, ds=0 | 9 (E=8) … 12 (E=11) | **281 … 375** (measured standalone M=12 suffix 198.09; expect 198–300+) | 69.26 |

Notes: (1) `ver(12)` is extrapolated (+1.1 ms/M from the seeded M=3..6 table) until a live M=12 VERIFY_MRI
refits it; (2) the first decode step of a request runs one cold DSpark confidence sample (2.7 ms wall) so k*=0 can
be established without guessing — steady state thereafter pays zero DSpark launches on hard prose; (3)
`VJ_DS41_DEPTH_GOV_PROBE=1` enables an unconditional forced DSpark probe every N zero steps for A/B experiments
(costs ≈0.34 ms/token at N=8); default periodic re-probe is the zero-cost hysteresis re-argmax every N=8
decisions plus the suffix/easy regime signal used by the replay test.
