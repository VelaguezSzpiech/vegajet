# W70 Opus Blind-Spot Audit — DeepSeek-V4.1-Flash-1214, Raw M=1, 3× MI50 TP=3

**Scope:** offline only: source reading, the strict ISA gate on built HSACOs, `pack.json`/`pack.idx` parsing, existing logs and rocprof DBs. Nothing touched `/dev/kfd`, `gpuq`, or `repo/`.
**Baseline:** `golden-v67-raw @ adbe687`, 87.07 tok/s = **11.49 ms/tok**. **Target:** ≥110 tok/s = **≤9.09 ms/tok** (−2.40 ms).
**Supporting files in this folder:**
- `bytes_model.txt` (script `scripts/bytes_model.py`)
- `gate_strict.txt` and `gate_audit.txt` (strict gate output)
- `pack_patterns.txt` (pack audit)
- `sym_map.txt` (symbol→HSACO map)
- `notes_kfd.md` and `notes_vm.md` (two sub-audits; I checked their main claims myself)

> **All ms/tok numbers below are estimates from code plus existing logs.** They are not new measurements. Each fix lists the live A/B that would confirm it.

---

## 0. Executive summary: what the coordinator missed

1. **The whole promoted "zero-host raw replay" stack has never run on Recipe D, and nothing says so.**
   - The replay gate requires a Q8_0 embedding table (`core/vm_engine.cpp:15700`).
   - Recipe D and `packs/ds41-twin2` both store `embed.weight` as verbatim BF16. In `pack.idx` the entry has `fmt=-1` and `disk_type=30`; `core/ggml_types.hpp:14` defines `BF16 = 30` and `Q8_0 = 8`.
   - So `replay == nullptr` on every token, and these promoted flags are **inert**:
     - `RAW_FAST_REPLAY`
     - `RAW_CSA_WOA_FUSE`
     - `SKIP_IDX_SHORT`
     - raw BAR0-only fences
     - the pinned result gather
   - Live decode runs the **legacy 3-slice re-enqueue path** instead. It rebuilds about 383 packets × 3 ranks per token while the GPUs sit idle, and uses the legacy SYSTEM-fence policy.
   - The `[ds41-raw] zero-host unavailable` warning (`:15772`) is only reachable *after* this gate passes, so it never prints. No log in the swarm tree contains `zero_host=1`.
2. **The "proven HBM2+BAR0 roofline at 82.86 tok/s / 130 tok/s physically unreachable" verdict (HANDOFF §6–7) is wrong.**
   - Per-kernel byte floors against live TAG-MRI timings (§1) show **6.23 ms/tok of latency above the bandwidth floor**.
   - Only `raw_gu` is bandwidth-bound, at 81.5% of 715 GB/s. The other five layer kernels run at **20–52%** of the floor.
   - The strict-gate `--audit` agrees: every slow kernel has a low dwordx4/vmcnt-wait ratio (x4/wait) of 0.22–0.79, versus 1.9–2.1 for the efficient ones.
3. **"Dead ends" that tested the wrong thing:**
   - `VJ_AQL_ACQ_NONE`/`RELEASE_NONE` *never touch* the SYSTEM fences around the ~80 collectives (`core/kfd_aql.hpp:85-91`). They only relax the already-cheap AGENT packets.
   - `WOB_MEGA_SPLIT` lost (+0.19 ms) *only* because the legacy fence policy adds four SYSTEM cache operations to every extra collective boundary.

**Gap closure (§3):** the conservative sum of the ten items is **−2.6 ms**, giving **~8.9 ms/tok ≈ 113 tok/s**. The midpoint is −3.6 ms, giving ~7.9 ms ≈ 127 tok/s. **Items #1 and #2 are plumbing, not kernel work; together they are worth about −1.0 to −1.7 ms.**

---

## 1. Where the 6.3 ms above the physics floor actually is (per-layer, critical rank 0 = 24 heads)

Byte floor at 715 GB/s from `pack.json` (see the §5 table). Live µs/call come from the v58 TAG-MRI on the legacy path, which *is* the live path (§0.1). MRI adds about 4 µs/launch of stamp inflation.

| Kernel (live symbol) | MB/rank/layer | Floor µs | Live µs/call | Excess µs | BW eff. | x4/wait | Grid (WGs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw_wob_mega` (wo_b K-strip + AR + hc_post + hc_pre(ffn) + router + top-6) | 12.21 | 17.1 | 72.6 | **55.5** | 23.5% | **0.43** | **40** |
| `sol_csa` + `raw_woa` (attention + wo_a 3/8) | 7.08 | 9.9 | 26.8+21.3 | **38.2** | 20.6% | 0.22 / 2.00 | 96 / 384 |
| `sol_dual` (hc_pre attn + rms + wq_a + wkv, all W4) | 7.13 | 10.0 | 35.7 | **25.7** | 27.9% | 0.79 | 104 (56 GEMV) |
| `k7_down` (6 routed + shared down, plus AR + hc_post) | 12.53 | 17.5 | 34.5 | **17.0** | 50.8% | **0.45** | 59 × 1024 |
| `sol_chain` (wq_b 24/64) | 8.85 | 12.4 | 23.8 | 11.4 | 52.0% | 1.91 | 384 |
| `raw_gu` (12 routed + 2 shared gate/up) | 25.07 | 35.1 | 43.0 | 7.9 | **81.5%** | 2.14 | 168 |
| **Per layer** | **72.86** | **101.9** | **257.7** | **155.8** | | | |
| **×40 layers** | **2.91 GB** | **4.08 ms** | | **6.23 ms** | | | |

Two more costs outside the per-layer kernels:
- **Per-token extras:** the LM head is 124.1 MB/rank (174 µs floor) against 258–268 µs live. The indexer adds 24 launches at about 0.42 ms, and these are dead at pos<512 (§2 #1).
- **Physics floor check:** 2.91 GB + 0.124 GB ≈ **3.04 GB/card → 4.25 ms**. That matches your 3.10 GB.
  - Note that the `trunk_audit` line overstates trunk bytes (1427.68 MB/rank). It charges wo_b at full K width (`core/vm_engine.cpp:2402-2444`): 943.72 MB against ~354 MB actually read.

---

## 2. Ranked Top-10 blind spots

### #1 — Zero-host raw replay is silently dead on Recipe D (BF16 embedding gate) — **−0.75 to −1.2 ms/tok**

**Evidence**
- `core/vm_engine.cpp:15697-15701`: `raw_candidate = … && emb_type_ == Q8_0 && …`
- `core/vm_engine.cpp:1480`: `emb_type_ = ti->type`
- `core/vm_weight_upload.cpp:410`: a verbatim pack tensor keeps its `disk_type`
- `pack.idx` `embed.weight`: `fmt=-1`, `disk_type=30` in **both** Recipe D and `packs/ds41-twin2`, so twin-smoke never exercised replay either. `core/ggml_types.hpp:10,14` defines Q8_0=8 and BF16=30.
- Replay-only features that are therefore dead:
  - CSA/WOA fusion and skip-idx: `core/vm_engine.cpp:16503-16516` and `:26076-26077`
  - the replay seed path: `vjds41seed::kQ8Symbol` only (`:15726`)
- Logs: W48A_3 ran with `RAW_ZERO_HOST=1` and logged `zero_host=0 reuse=0` on 64/64 tokens. No log anywhere has `zero_host=1`. The W54B "live-proven FAST_REPLAY" run also had `TAG_MRI`/`RANK_MRI` set, and those force the legacy path anyway (`:15693-15699`).
- Consequences:
  - The `SKIP_IDX_SHORT` credit in HANDOFF (86.01→89.47) belongs entirely to the `sol_chain` fix.
  - The `CSA_WOA_SPLIT` "dead end" (80.21 vs 86.01) compared two legacy variants.

**Impact math (rank 0)**

| Component | Basis | Savings |
|---|---|---:|
| (a) Host packet rebuild + round trips while the GPU idles | Legacy `submit_ms` 0.30–0.40, `readback_ms` 0.05–0.07 and input copy ~0.03 ms/tok (W48A), versus replay patch-only ≈ 0.05 | **−0.30 to −0.45 ms** |
| (b) `SKIP_IDX_SHORT`, 24 launches/tok at pos<512 | MRI: `raw_idx_score_select` 8×23.1 µs = 0.185, indexer `wq_b` `trunk_gemv_b` (4096×1280) 8×30 µs = 0.24, `weights_proj` `trunk_gemv_sk` 8×12.4 µs = 0.10; minus ~0.1 ms stamp inflation | **−0.35 to −0.45 ms** |
| (c) `CSA_WOA_FUSE` | −40 launches, but the fused kernel has its own problems (#5) | **−0.1 to −0.3 ms** |

**Fix (step by step)**
1. Give replay a non-Q8 seed. **A non-Q8 seed already exists:** the verify path picks `q8 ? vjds41seed::kQ8Symbol : vjds41seed::kSymbol` (`core/vm_engine.cpp:19964`; the verify fallback chain is at `:20020-20026`).
   - In the replay binder (`:15726`), choose `kSymbol` when `emb_type_ == BF16`.
   - Either stage the host-decoded F32 row (`:15859`, bit-identical to today), or a BF16 row that the seed widens with `u<<16`.
   - Relax `:15700` to `emb_type_ ∈ {Q8_0, BF16}`. Make `rawhost::finite_q8_scales` (`:15774`) pass through for BF16.
2. Print a one-line reason whenever `raw_candidate` is false and RAW flags are set. Silent gating is the root cause here.
3. Validate in this order:
   1. twin2 15 s smoke (launch-count invariant)
   2. 40L `--serve-socket` with `VJ_DS41_RAW_HOST_MRI=1` (it does **not** disable replay); expect `zero_host=1 reuse=1`
   3. 64-token sha256 parity against `d837e989…`
   4. 128-token and 600-token runs, to cover `pos ≥ 128` (`kCsaGridPosCut`) and `pos ≥ 512` (skip-idx off, CSA fusion off)

**Risk:** the replay path has never been qualified live at 40L. Treat its first run as a new code path, with the full parity, BAR0-timeout and `gpuq` health checks.

### #2 — SYSTEM-scope L2 flush/invalidate storm around the ~80 collectives; the "fence dead end" tested the wrong flags — **−0.25 to −0.5 ms/tok**

**Evidence**
- Live (legacy) enqueue uses `kfd::assign_aql_batch_fences` (`core/vm_engine.cpp:25855`, policy at `core/kfd_aql.hpp:62-92`). For every system collective it applies:
  - a SYSTEM **release** on the packet before it
  - SYSTEM acquire **and** release on the collective itself
  - a SYSTEM **acquire** on the packet after it
- That is about **163 SYSTEM acquires (L2 invalidate) + 163 SYSTEM releases (L2 writeback) per token per rank**.
- `VJ_AQL_ACQ_NONE` / `RELEASE_NONE` keep all of those SYSTEM fences (`kfd_aql.hpp:85-91`: `after_sc && (!local || opt.acq_none)` still selects SYSTEM). They only move AGENT→NONE on ordinary packets.
- So "ACQ_NONE = 0 gain" (`PROVEN_MOVES_AND_DEAD_ENDS.md:27`, Waves 33/41) says nothing about the expensive fences.
- The raw policy (`kfd_aql.hpp:130-145`, inert because of #1) already drops the neighbour spreading. It does not read the env flags at all (`notes_kfd.md` #4).

**Impact math**
- Calibration from your own dead end: `WOB_MEGA_SPLIT` added one collective boundary per layer and cost **+0.19 ms** ("4× system fences"). That is ≈ **1.2–2.4 µs per SYSTEM cache operation**.
- Legacy → raw policy: about 163 fewer SYSTEM operations ≈ **−0.2 to −0.4 ms**.
- Raw policy → AGENT *acquire* on BAR0 collectives: about 80 fewer operations, another **−0.1 to −0.2 ms**.
  - This should be legal: the payload is mapped PUBLIC|COHERENT (UC on gfx906), the flags are UC (`kfd_runtime.cpp:888-894, 931-932`), and the kernels already do `s_waitcnt vmcnt(0); __threadfence_system()` + `buffer_wbinvl1_vol` (`vj_bar0_direct_push.hiph:116-191`).

**Fix**
1. Land #1, which switches to `assign_aql_raw_fast_fences`.
2. Add `VJ_AQL_RAW_BAR0_ACQ_AGENT=1` to `assign_aql_raw_fast_fences`. Keep the SYSTEM **release** on collectives and SYSTEM/SYSTEM on the closing BARRIER_AND.
3. Change the BARRIER_AND acquire from SYSTEM to NONE (`kfd_aql.hpp:216-218`, `kfd_runtime.cpp:3457`).
4. A/B for 64 tokens × 3 sweeps with sha256 parity, then a 600-token BAR0 soak.
5. Fix the misleading startup line `[aql] rank0 token plan sys/agent/none` (`vm_engine.cpp:1519-1535`). It prints counts from the batch policy, not the policy actually used.

### #3 — `raw_wob_mega`: 40-CU GEMV + four serial fan-ins = 55 µs/layer of latency — **−0.5 to −1.0 ms/tok**

**Evidence**
- Grid is `tiles = 5120/128 = 40` WGs × 512 threads (`ops/kernels/vj_ds41_raw_wob_ar_overlap.hpp:12-14`), so **20 of 60 CUs are idle** for an 8.85 MB GEMV.
- `project()` reads the epoch, then `stage4` (activation → LDS), and only then makes the weight SRD and loads (`vj_ds41_raw_wob_bar0.hip:24-40`). HBM is idle for the whole prologue.
- After the push, `raw_boundary` chains these steps (`vj_ds41_hc_boundary_fused.hip:145-170`, `vj_ds41_raw_mega_recv.hip:68-116`):
  1. BAR0 peer wait
  2. mix arrival (24 WGs read `hc_ffn_fn`, 1.97 MB F32)
  3. last-arrival Sinkhorn-20
  4. grid sense barrier
  5. router 34 groups (1.39 MB BF16)
  6. last-arrival `select6`
- That is **four fan-in points**, each an atomic plus a threadfence plus a single-WG tail.
- The ISA audit shows `x4/wait = 0.43` with **60 vmcnt waits** in 3,052 instructions (`gate_audit.txt`).
- Excess **55.5 µs/layer × 40 = 2.2 ms/tok**: the single largest bucket.

**Fix**
1. **Weight-first prologue.** Issue the first K-stripe of the tile's W4 rows and scales into VGPRs before the epoch read and `stage4`. This is bit-exact because the arithmetic order is unchanged.
2. **Use the 20 idle CUs as L2 warmers.** Launch 60 WGs. WGs 40–59 do cached loads of `hc_ffn_fn` + the router slice (3.36 MB, which fits in the 4 MB L2) during the GEMV phase, then exit **without** joining the grid barrier. Barrier membership stays 40; the `wob_160` failure came from growing it. Keep wo_b streaming nontemporal so the warm lines survive.
3. **Drop one fan-in.** Every mix-arrival WG redundantly computes Sinkhorn-20 on the 4×4 matrix (about 1.3 k FLOP), instead of the last-arrival WG doing it alone.
4. Double-buffer the `project()` loop (`#pragma nounroll` with a `pending` register set, as `route272` already does). Target x4/wait ≥ 1.5 without exceeding 40 VGPR or 14 KB `.text`. W56A failed at 21.9 KB `.text`.
5. Target **≤ 45 µs/call** = −27 µs/layer. The conservative case is −12 µs/layer (−0.5 ms).

### #4 — `sol_csa` + `raw_woa` (48 µs against a 9.9 µs floor), and the fused `sol_csa_woa` that #1 will switch on is itself unsafe for speed — **−0.4 to −0.7 ms/tok**

**Evidence**
- `raw_woa` uses 384 WGs × 4 rows. Each WG re-quantises the whole 4096-wide `x` (`stage8`) **before** issuing its 16 KB of weight loads (`vj_ds41_raw_strip.hip:56` then `:59`). That is 384 redundant activation passes per call.
- `sol_csa` at pos ~25–35 is pure latency (12.8 µs standalone in rocprof) with `x4/wait = 0.22`.
- The fused `vj_ds41_sol_csa_woa` (`vj_ds41_sol_csa_woa.hip`):
  - `woa_tile` → `stage8` runs **inside** the per-tile ticket loop (`:47`), so there are 768 re-quantisations per call on rank 0.
  - "A helper samples readiness ONCE" (`:3`): helpers launched before attention finishes retire immediately, so wo_a falls onto late WGs and the last producer head of each group. Throughput then depends on dispatch timing.
  - It uses **15,484 B LDS**, above the 10.8 KB cliff, so at most 4 WGs/CU.
  - Nobody has ever profiled it, because of #1.

**Fix**
1. `raw_woa`: move the weight loads before `stage8` (bit-exact), and use 8 rows per WG (the `Pair` path) → 192 WGs.
2. `sol_csa_woa`:
   - Hoist `stage8` out of the ticket loop: quantise each group's `x` into LDS once per WG and reuse it while `tile/256` is unchanged.
   - Replace single-sample readiness with a bounded spin (s_sleep(1), ≤ ~15 µs, then retire). Deadlock-safe, because producers are dispatched first in the same packet.
   - Trim LDS to ≤ 10.8 KB (scale/sum arrays to f16/i16, or reuse the CSA `values` buffer).
3. Benchmark fused against split under replay, with a stamp MRI added inside RawSlice (#9).
4. Target: fused ≤ 30 µs, i.e. **−10 to −18 µs/layer**.

### #5 — `sol_dual` runs a ~5 µs activation chain before its first weight byte — **−0.3 to −0.55 ms/tok**

**Evidence**
- `collapse(h, group == 0, stage)` (`vj_ds41_sol_dual.hip:133`) streams H (80 KB F32) **twice**, with three `__syncthreads`. Only then are the weight SRDs created (`:135`).
- Of the 104 WGs (`kDualGrid = 48 mix + 56 GEMV`, `vj_ds41_raw_sol.hpp:16-18`), the 56 GEMV WGs each sit alone on a CU with 8 waves (2 waves/SIMD).
- A last-arrival `rms_quant_row_fast` adds a serial tail (`:150-165`).
- Efficiency 27.9%; `x4/wait = 0.79`.
- **Real LDS is 20,720 B.** HANDOFF's "38V / 8.57 KB" is the `.text` size. With 20.7 KB LDS the kernel gets 3 WG/CU, which is not binding at 1.7 WG/CU, but the ledger is wrong.

**Fix**
1. Pre-issue pass-0 W4 rows and scales (5 × uint4/lane) before `collapse()`. The VGPR budget is tight at 38/40, so drop to one pass in flight if needed.
2. Raise the GEMV WG count: 112 WGs × 16 rows over 60 CUs, so every CU streams.
3. Overlap the RMS tail of the kv side (512 rows) with the q side.
4. Target ≤ 24 µs/call (−11 µs/layer). `SOL_DUAL_SPLIT` (+0.52 ms) failed because it serialised `sol_mix`; keep mix inside this one kernel.

### #6 — Engram slices: two extra full GPU drains per token, plus cold SATA I/O hidden by a warm LRU — **−0.12 to −0.25 ms/tok (bench); −1.0 to −1.4 ms/tok (real serving)**

**Evidence**
- `EngramStage::run` loops submit(i) → read(i) → **wait() all ranks** → publish → next (`core/ds41_engram_async_stage.hpp:61-69`; drain at `vm_engine.cpp:16532`).
- The legacy path has **7 synchronous GPU round trips per token** (`notes_vm.md` §1): input copy, 3 slices, 2 Engram row copies, and the IoBlock readback through `dispatch_sync`.
- Engram rows for layers 1 and 14 come via io_uring O_DIRECT from `$MNT/h` = ntfs3 on a **SATA Samsung 850 EVO** (`/dev/sdf`, ROTA=0).
  - That is 24 rows × 2 layers × (4 KiB weight + 4 KiB scale windows) = **96 random reads/tok for 12.7 KB of useful data**.
  - Measured `post_submit_read_us` was 1.35–1.76 ms (`post_reboot_results_20261216-230508/S2N_async_engram_solo.log`).
- Only layer 0 (~0.29 ms) runs before layer 1 needs its rows, so a **cold token stalls ~1.0–1.4 ms**. The T0 LRU (64–512 MB) hides this in `--sweep`/`eval` benchmarks.
- **Check whether 87.07 tok/s was a warm run.** If it was, production M=1 is closer to ~80 tok/s.

**Fix**
1. Submit the token once. Gate each Engram consumer with an AQL BARRIER_AND whose `dep_signal` is a host-owned HSA signal. The host writes the rows into a per-cut pinned region and decrements the signal; the CP waits in hardware with no CU spin.
2. Keep the 6.1 GB of scale planes resident in RAM, which halves the IOPs. Read 512 B-aligned windows, not 4 KiB.
3. Move the Engram tables (203 GB) to the NVMe tier per `/etc/workstation/STORAGE.md`. Order the layer-1 windows ahead of the layer-14 windows in the T0 submission.
4. Send the expanded rows to the GPU as BF16 instead of F32 (`vm_ds41_engram_host.cpp:180-186` widens them on the host), which halves the copy-packet bytes.

### #7 — The same "activation before weights" prologue in the remaining kernels, plus a weak live down kernel — **−0.3 to −0.6 ms/tok**

**Evidence**
- `raw_gu`: `eid` → `stage_gu(x)` (1280 float4 loads, quantise, LDS) → `__syncthreads` → only then `gu_rows` loads weights (`ops/kernels/vj_ds41_k7_v3.hip:139, 153, 174`). The weight address depends only on `eid`.
- `sol_chain`: `q[t] = tb_ld128_cached(x)` → `__syncthreads` before any weight load (`vj_ds41_sol_chain.hip:163-166`).
- **The live down kernel is `vj_ds41_k7_down` from `vj_ds41_k7_moe.hsaco`, not the promoted `raw_k7`.**
  - `vm_lower_ds41.cpp:2604` strips the v2/v3/raw attributes under `raw_sol_v2`, which leads to the default branch at `vm_ds41_dispatch.cpp:2171`.
  - That kernel **fails the strict gate at 43 VGPR** (40 allowed). It has 6 MUL32, `x4/wait = 0.45` and LDS 13,348 B.
  - At 1024 threads it is 1 WG/CU either way, so the VGPR failure is not an occupancy cliff, but its load pipelining is the worst of the MoE kernels.
- `vj_ds41_head`: `x4/wait = 0.14` and a **TERMINAL_DRAIN** audit fail (`gate_audit.txt`). It takes 258 µs against a 174 µs floor.
- `trunk_gemv_b` / `_ultra` / `_dual`: TERMINAL_DRAIN fails as well.

**Fix**
1. In `gu()`, issue the first `burst` loads right after `eid` resolves and before `stage_gu`. They use separate VGPRs, so the result is bit-exact.
2. Rewrite `k7_down` for ≤40 VGPR, 0 MUL32 and x4/wait ≥ 1.5, keeping the 59-tile BAR0 layout. The `raw_down` 180-WG election was the failure, not the x4 schedule.
3. `head`: double-buffer the Q4 stripes (x4/wait 0.14 → ≥1.5) and fix the terminal drain.
4. Budget:

| Kernel | Savings per call/layer |
|---|---:|
| `gu` | −2 to −4 µs |
| `chain` | −2 to −3 µs |
| `down` | −4 to −8 µs |
| `head` | −30 to −60 µs |

### #8 — Barrier bit on ~every packet, and the overlap mechanism is disabled — **−0.2 to −0.5 ms/tok**

**Evidence**
- `build_prebaked_specs` sets `barrier=1` on every launch except FP4 siblings (`vm_engine.cpp:25770-25791`).
- `VJ_AQL_CHAIN` is off by default (`core/vm_aql.hpp:80-86`) and is **hard-failed** on the raw path for bytecode launches (`vm_engine.cpp:25756-25759`).
- About 2.2 µs/launch of AQL gap × ~396 ≈ 0.87 ms/tok.

**Fix**
- After #3–#7 make every kernel weight-first, set `barrier=0` on selected non-collective successors: `sol_dual→sol_chain` and `sol_chain→sol_csa`.
- Each successor first streams its *own* weights into VGPRs and L2, then does a bounded acquire-spin on a per-layer epoch word written by the predecessor's last WG. This is the same deadlock-free producer-first ordering `sol_csa_woa` already relies on.
- Keep `barrier=1` around every BAR0 collective.

### #9 — Measurement blind spots that produced wrong conclusions — enabling (0 ms direct, but gates #1–#8)

1. **No profiler can see the path you will ship.** Any of `TAG_MRI`, `RANK_MRI`, `VM_PROFILE`, `SYNC_STEP` or `AQL_NO_FENCE` forces the legacy step (`vm_engine.cpp:15693-15699`, `:15905`).
   - **Fix:** inject the rank-0 `vj_kfd_stamp_realtime` packets into `RawSlice::specs` inside `submit_raw_slice`, after fusion.
2. **`trunk_audit` overstates trunk bytes.** It charges wo_b at full K width (`vm_engine.cpp:2402-2444`). Also, "N×MB" means N calls *totalling* that MB.
3. **The HANDOFF ledger records `.text` size as LDS.** `sol_dual` is 20,720 B LDS, not 8.57 KB. Re-baseline every "x KB LDS" claim from `gate_strict.txt`.
4. **The roofline verdict ignored per-kernel efficiency.** Only `raw_gu` is bandwidth-bound.
5. **Serve traps.**
   - `serve` defaults to `VEGAJET_DS41_VERIFY=6`, which disables the `scalar` raw lowering (`vm_lower_ds41.cpp:412`). Production M=1 therefore never gets the 383-launch raw plan.
   - `serve --raw` returns before `apply_ds41_promoted_defaults` (`ds41_defaults.hpp:115`).
6. **Warm Engram LRU.** Benchmarks measure a warm cache; see #6.

### #10 — 24/16/24 leaves rank 1 idle ~11.6 µs/layer, plus an L1I cliff in the indexer kernel — **−0.05 to −0.15 ms/tok**

**Evidence**
- Rank 0/2 read 72.86 MB/layer and rank 1 reads 64.60 MB (`bytes_model.txt`), while MoE stays at 33.4/33.3/33.3 (`hw_profile.json` `tp_weights`).
- The answer to "Is rank 1 still stalling ranks 0 & 2?" is **no. The reverse is true**: ranks 0 and 2 are critical, and rank 1 spins about 0.46 ms/tok at the ARs.
- `raw_idx_score_select` has **17,280 B `.text` (>16 KB L1I)**, 24 MUL32 and x4/wait 0. It runs 8×/tok at pos ≥ 512 (and today at every position, see #1).

**Fix**
1. Split MoE `inter` 704/896/704. This must be a multiple of 64 because of the `w2` Q3 group-64 along K.
   - Each 64-row group is worth 3.13 MB/layer/rank (6 routed × 430 KB + shared 553 KB).
   - Result: rank 0 = 69.73 MB, rank 1 = 70.87 MB, so the critical path drops by 1.99 MB/layer = −2.8 µs/layer = **−0.11 ms**.
   - Validate rank 1's Gen3 x8 BAR0 push latency does not erase the gain.
2. Trim `raw_idx_score_select` to ≤14 KB `.text` and remove the MUL32s. This matters for long contexts.

---

## 3. Gap-closure ledger (11.49 → ≤ 9.09 ms)

| # | Item | Conservative | Midpoint | Kind |
|---|---|---:|---:|---|
| 1 | Unblock replay (BF16 seed) → prebaked, skip-idx, CSA fuse | −0.75 | −1.00 | plumbing |
| 2 | Raw fence policy + AGENT acquire on BAR0 | −0.25 | −0.35 | plumbing |
| 3 | `raw_wob_mega` latency chain | −0.50 | −0.75 | kernel |
| 4 | `csa`/`woa` (fused, hoisted stage8, bounded spin) | −0.40 | −0.55 | kernel |
| 5 | `sol_dual` weight-first + 112 GEMV WGs | −0.30 | −0.40 | kernel |
| 6 | Engram single submission (warm bench) | −0.12 | −0.18 | plumbing |
| 7 | `gu`/`chain`/`down`/`head` weight-first + x4 | −0.30 | −0.45 | kernel |
| 8 | Barrier-free weight prefetch on 2 edges/layer | −0.00 | −0.25 | runtime |
| 10 | MoE 704/896/704 rebalance | −0.05 | −0.10 | plumbing |
| | **Total** | **−2.67 ms → 8.82 ms = 113 tok/s** | **−4.03 ms → 7.46 ms = 134 tok/s** | |

The items are not perfectly additive: #8 overlaps #3–#7, and #2 depends on #1. **Order of attack:** #1 → #9.1 (stamp MRI on replay) → #2 → #6.1 → #3 → #4 → #5 → #7 → #10 → #8. **#1 + #2 alone are expected to reach ~10.0–10.3 ms (97–100 tok/s)** with no kernel changes.

---

## 4. HSACO strict gate — every kernel actually dispatched in live Raw M=1

Command: `python3 repo/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir repo/build-gpu …`, run once in normal mode and once with `--audit`. Output is in `gate_strict.txt` and `gate_audit.txt`. The symbol→object mapping comes from `sym_map.txt` and the dispatch code (`vm_ds41_dispatch.cpp:804/937/2171`, `vm_engine.cpp:6889/8329/9347/9425`).

| Live symbol (object) | VGPR | LDS B | .text B | MUL32 | x4/wait | WGs | Flags |
|---|---:|---:|---:|---:|---:|---:|---|
| `raw_wob_mega` (raw_wob_mega) | 40 | 8,440 | 15,576 | 0 | **0.43** | **40** | underfill; .text 94% of L1I; 60 waits |
| `sol_dual` (sol_dual) | 38 | **20,720** | 8,572 | 0 | 0.79 | 104 | LDS >10.8 KB (512-thr → 3 WG/CU); HANDOFF mislabelled |
| `sol_csa` (sol_csa) | 38 | 10,360 | 5,568 | 0 | **0.22** | 96 | underfill |
| `sol_csa_woa` (sol_csa, inert today) | 38 | **15,484** | 9,452 | 0 | 0.29 | 1,632 | LDS cliff → 4 WG/CU |
| `sol_chain` (sol_chain) | 34 | 0 | 9,272 | 0 | 1.91 | 384 | OK |
| `raw_woa` (raw_strip) | 34 | 5,120 | 2,892 | 0 | 2.00 | 384 | stage8 before weights |
| `raw_gu` (raw_k7) | 40 | 7,808 | 5,844 | 0 | 2.14 | 168 | OK (81.5% BW) |
| **`k7_down` (k7_moe)** | **43 ✗** | 13,348 | 6,812 | **6** | **0.45** | 59×1024 | **strict-gate FAIL** |
| `raw_idx_score_select` | 40 | 6,152 | **17,280** | **24** | 0.00 | 8/tok | **L1I cliff >16 KB** |
| `head` | 40 | 10,304 | 10,724 | 2 | **0.14** | 1/tok | **TERMINAL_DRAIN fail** |
| `trunk_gemv_b` / `_ultra` | 40 | 10,240 / 6,400 | 5,860 | 3 | 1.58 | 10+4/tok | TERMINAL_DRAIN fail |
| `trunk_gemv_sk` | 35 | 10,244 | 2,656 | 1 | 0.90 | 15/tok | — |
| `fp4_row_fast`, `pool`, `engram*`, `rms_quant`, `quant_aux`, `hc_pre` | ≤27 | ≤48 | ≤2,844 | ≤6 | — | small | OK |

The hot path has **six underfilled grids (<120 WGs on 60 CUs)**: `raw_wob_mega` 40, `k7_down` 59, `raw_mega/sol_mega` 58, `sol_csa` 96, `sol_dual` 104 (56 doing GEMV), and `csa_fast` 22 (long context).

---

## 5. Weight bytes per card (Recipe D, rank 0 under 24/16/24, decode pos < 512)

| Family | Disk → runtime format | Sharding | MB/layer/rank | MB/token/rank | ms @715 |
|---|---|---|---:|---:|---:|
| Routed experts gate+up (12 mats) | FP4 → **Q3_DOT8 3.5 bpw** | inter 1/3 | 20.64 | 825.8 | 1.155 |
| Routed experts down (6 mats) | FP4 → Q3_DOT8 | inter 1/3 | 10.32 | 412.9 | 0.577 |
| Shared expert w1/w3/w2 | FP8 → Q4_DOT8 4.5 bpw | inter 1/3 | 6.64 | 265.4 | 0.371 |
| wq_b | FP8 → Q4_DOT8 | heads 24/64 | 8.85 | 353.9 | 0.495 |
| wo_b | FP8 → Q4_DOT8 | K-strip 3/8 | 8.85 | 353.9 | 0.495 |
| wo_a | FP8 → **W4** (TRUNK_ALL_W4) | groups 3/8 | 7.08 | 283.1 | 0.396 |
| wq_a | FP8 → W4 | **replicated** | 3.69 | 147.5 | 0.206 |
| wkv | FP8 → W4 | **replicated** | 1.47 | 59.0 | 0.082 |
| hc_attn_fn + hc_ffn_fn | **F32** | **replicated** | 3.93 | 157.3 | 0.220 |
| Router `ffn.gate` (136 kept) | BF16 | **replicated** | 1.39 | 55.7 | 0.078 |
| LM head | BF16 → Q4_DOT8 | vocab 1/3 | — | 124.1 | 0.174 |
| Indexer (q_b, proj, k) / compressor | Q4/Q8 | replicated | 8 or 4 layers only | ~45 | 0.06 |
| **Total (critical rank)** | | | **72.86** | **~3.07 GB** | **~4.30** |

- No unexpected FP32 or BF16 sits on the hot path. wo_a is W4 at runtime: the dry-run "accepted as bf16" line is only a probe (`ds41_bringup.cpp:332-345`). The compressor is Q8 at runtime.
- `TRUNK_ALL_W4` makes the "lossless" track lossless only against the repo's own baseline, not against the FP8 checkpoint.

**Byte-reduction options (Track B, all lossy, quality gate required).** The ms figures assume the freed bytes come off a bandwidth-bound kernel. Today only `raw_gu` is, so most of these gains land **only after #3–#7**.

| Lever | Bytes saved per token/rank | ms saved | Notes |
|---|---:|---:|---|
| `MAX_EXPERTS=5` | −206 MB | **−0.29** | `sol_mega` cap fix exists (`lanes/w55e-max-experts`); `raw_gu` early-outs on `eid<0` |
| `MAX_EXPERTS=4` | −413 MB | −0.58 | Measured −0.46 ms at 86.14 tok/s. HANDOFF: do not go to k=3 |
| FWHT-Q2 on routed w1/w3 only (2.5 bpw) | −236 MB | −0.33 | Previous Q2 failed on quality (wcos ≤ 0.945); needs FWHT + ≥0.985 cosine + quality eval ≥95% |
| `HC_FN_BF16` | −79 MB | −0.11 | Measured neutral only because the kernels are latency-bound; **re-test after #3/#5** |
| Router Q8 | −28 MB | −0.04 | Routing-sensitive; low value |

---

## 6. Dead ends that failed only because of a fixable cause

| Dead end (HANDOFF / PROVEN_MOVES) | Real cause | Verdict |
|---|---|---|
| `VJ_AQL_RELEASE_NONE` / `ACQ_NONE` "0 gain" | The flags never touch the SYSTEM fences around collectives (`kfd_aql.hpp:85-91`); tested in Waves 33/41 | **Invalid test.** Retest as #2 |
| `RAW_FAST_REPLAY`, `RAW_CSA_WOA_FUSE`, `SKIP_IDX_SHORT` "promoted wins" | Never executed (BF16 embedding gate) | **Never measured.** #1 |
| `VJ_DS41_CSA_WOA_SPLIT` (80.21 vs 86.01) | Compared two legacy variants; fusion never ran | Re-run under replay with the #4 fixes |
| `VJ_DS41_WOB_MEGA_SPLIT` (+0.19 ms, "4× system fences") | The legacy fence policy adds 4 SYSTEM cache operations per extra collective boundary | **Likely positive under the raw fence policy**, because the split allows a 60-WG GEMV |
| `WOB_MEGA_160WG` (+0.56 ms) | 160-WG grid-barrier membership + 4× `stage4` + 64 B bursts | Keep 40 barrier members and add non-member L2-warm helpers (#3.2) |
| `W56A` unrolled `wob_mega` (21.9 KB `.text`) | L1I thrash | Fixable: unroll only the weight-issue loop, keep ≤14 KB |
| `W59_K7 lean/combined` (19–19.9 KB `.text`) | L1I thrash | Fixable: same discipline |
| `VJ_DS41_HC_FN_BF16` "speed-neutral" | Latency-bound `sol_dual`/`wob_mega` hide the bytes | Re-test after #3/#5 (Track B, lossy) |
| `W59_MAIL 180×512` "AQL gap only 2.2 µs" | Measured on the legacy path, where launch cost is dominated by host rebuild and SYSTEM fences | Re-measure under replay |
| "Roofline proven at 82.86 / 130 unreachable" | Ignored per-kernel efficiency (20–52%) | **Invalid** (§1) |

Legitimate dead ends: `SOL_DUAL_SPLIT` (serialised `sol_mix`), `KV_COMP_FUSE` (1-ULP, not bit-exact), and naive zero-LUT Q2 (quality).

---

## 7. Checked and not a problem

- **Doorbells:** one write-pointer store and one doorbell per rank per slice. All ranks are staged before any doorbell.
- **Rings:** 2048 slots, never wrapped.
- **Waiting:** no `usleep`/`yield` on the hot path. In-kernel spins use `s_sleep 1` (~37 ns).
- **Sampling:** argmax runs on the GPU and only 64 B come back. The 129,280 logits are not copied on the greedy path.
- **AllReduce:** an in-kernel spin on UC flags, with no host mediation.
- **Replicated token-mixer warning:** by design (MLA, single latent KV head). The replicated bytes are wq_a + wkv + hc_fn + router ≈ 10.5 MB/layer. Sharding wq_a/wkv/gate was measured net-negative because of the extra AR.
