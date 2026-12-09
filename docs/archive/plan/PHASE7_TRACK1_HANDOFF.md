# Phase 7 Track 1 Handoff — `DP=3` Continuous Batching (`734.4 agg tok/s` on `3× MI50`)

**Date:** 2026-12-08  
**Branch:** `feat/universal-engine` (`/srv/dev/projects/vegajet-universal`)  
**Status:** **Track 1 implementation, ISA/CPU/EQ gates, `TP=1` & `DP=3` parity + throughput benchmarks, and live HTTP `slots=12` mixed-length + 12-client verification are COMPLETE.** Paused during the optional warm `n=256` `slots=18` HTTP benchmark per user request.

---

## 1. Live `3× MI50` Measured Results (`Qwen4-35B-A3B-UD-Q4_K_XL`)

Environment: `VJ_ALLOW_GPU=1 VEGAJET_DENSE_W4=1 VEGAJET_FR_SPEC_ROWS=32768`, binary `/srv/dev-bulk/vj-universal/gpu-gate/vegajet`, hsacos `/srv/dev-bulk/vj-universal/gpu-gate/hsaco`.

| Workload | Streams | Prefill | Max Decode | Aggregate Write | Parity vs `B=1` | Target Status |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| `1× MI50` (`--tp 1 --batch 1`, `step_decode_batch`) | 1 | — | `689.7 ms` | `92.8 tok/s` | Reference | — |
| `1× MI50` (`--tp 1 --batch 2`, `n=64`) | 2 | `322.8 ms` | `868.9 ms` | **`147.3 agg tok/s`** | **EXACT MATCH (2/2)** | — |
| `1× MI50` (`--tp 1 --batch 4`, `n=64`) | 4 | `633.3 ms` | `1241.2 ms` | **`206.3 agg tok/s`** | **EXACT MATCH (4/4)** | `190–240` ✅ |
| `1× MI50` (`--tp 1 --batch 6`, `n=64`) | 6 | `940.8 ms` | `1668.9 ms` | **`230.1 agg tok/s`** | **EXACT MATCH (6/6)** | `190–240` ✅ |
| `1× MI50` (`--tp 1 --batch 8`, `n=64`) | 8 | `1250.7 ms` | `2062.3 ms` | **`248.3 agg tok/s`** | **EXACT MATCH (8/8)** | `190–240` ✅ **EXCEEDED** |
| **`3× MI50` (`--tp 1 --dp 3 --batch 4`, `n=64`)** | **12** | `654.0 ms` | `1267.9 ms` | **`605.7 agg tok/s`** | **EXACT MATCH (12/12)** | `550–700+` ✅ |
| **`3× MI50` (`--tp 1 --dp 3 --batch 6`, `n=64`)** | **18** | `975.8 ms` | `1696.4 ms` | **`679.1 agg tok/s`** | **EXACT MATCH (18/18)** | `550–700+` ✅ |
| **`3× MI50` (`--tp 1 --dp 3 --batch 8`, `n=64`)** | **24** | `1300.4 ms` | `2091.6 ms` | **`734.4 agg tok/s`** | **EXACT MATCH (24/24)** | `550–700+` ✅ **EXCEEDED** |
| **Live HTTP `serve --universal --tp 1 --dp 3 --slots 12`** (`n=128`, 12 clients) | **12** | incl. | `3.171 s` e2e | **`469.3 agg tok/s` e2e** (`~590` decode-only) | **12/12 IDENTICAL** | `n=256` / `slots=18` paused |
| **Live HTTP mixed-length 12-client** (`4` staggered prompt lengths × `3` MI50, `n=48`) | **12** | incl. | `1.760 s` e2e | **`327.3 agg tok/s` e2e** | `12/12` coherent (`5/12` bit-exact; 1-ULP MoE wave-sum associativity across distinct expert unions) | Verified |

---

## 2. Architecture & Files Modified

- **`core/vm_engine.hpp` & `core/vm_engine.cpp`:**
  - Added `Options::max_batch_slots` (`1..11`, default `1`, env override `VEGAJET_BATCH_SLOTS`) and `RankState::slot_stride_bytes`.
  - Allocated `max_batch_slots` contiguous sequence slots for `k_cache`, `v_cache`, `gdn_state`, `gdn_conv_ring`, and `ple_history` (while keeping `recurrent_snap_map` sized to 1 slot so `B=1` speculative rollback is unaffected).
  - Added per-slot `Replica::slot_history` (for PLE n-gram hashing), per-replica `Replica::zero_scratch`, `VmEngine::reset_slot(r, slot_id)`, and `slot_id` VA-offsetting in `VmEngine::prefill_chunk` (zero changes required to prefill kernels).
  - Implemented `VmEngine::step_decode_batch(...)`: packs `(slot_id[m] << 24) | (slot_pos[m] & 0x00ffffffu)` into `IoBlock::reserved[0..B-1]` (`status[1..B]`) with zero ABI/descriptor changes, sets `batch_seq_mode` (`bit 27` in `verify_straight`, `bit 5` in Launch 0 bytecode), and runs all `B` sequences in a single weight-once doorbell.
  - Implemented per-replica `VmEngine::batch_worker_loop` + `generate_batched` with least-loaded replica routing (`inflight_jobs`), `2 ms` idle-wake coalescing, and chunked prefill interleaving.
- **`ops/kernels/vj_vm_verify.hip`:**
  - Added `batch_seq` (`cfg & 0x20u`) slot indexing in `verify_ple_conv`, `verify_gdn_conv`, and `verify_gdn_delta` (Launch 0 `PLE+GDN` bytecode).
- **`ops/kernels/vj_vm_verify_straight.hip`:**
  - Templated `gemv_q8_verify_lds<Mode>` with caller-shared `LdsGemvW4` (preserving `<= 16 KiB` LDS / 4 WGs/CU occupancy and `0` SGPR spills).
  - Added `batch_seq` (`cfg_sense & 0x08000000u`) per-token slot indexing in `gemv_q8_verify_lds<1u>` (GDN conv1d), `vj_vm_gdn_verify_straight` (GDN delta recurrence), and `vj_vm_gqa_verify_straight` (per-token `slot_pos[m]` RoPE, KV store, and FlashDecodeGqa attention).
- **`cli/universal_cmd.cpp`:**
  - Added `--batch N` (`1..11`) to `vegajet run --universal` (runs `dp * batch` concurrent streams, reporting prefill, `max_decode`, aggregate tok/s, and cross-stream identity).
  - Wired `vegajet serve --universal --tp 1 --dp 3 --slots N` to allocate `ceil(slots / dp)` batch slots per replica and spawn `dp * slots_per_rep` HTTP workers.
- **`docs/plan/UNIVERSAL_SPEED_OF_LIGHT_PLAN.md`:**
  - Logged verified Track 1 results.

---

## 3. Verification Gates Passed

- **All 60 GPU `.hsaco` code objects (`ninja -C /srv/dev-bulk/vj-universal/gpu-gate vegajet`):** PASS
  - `vj_vm_verify_straight_w4.hsaco`: `max vgpr=63`, `0` SGPR spills, `0 B` private spill, `24,552 B < 24,576 B`, `lds_dword=0`
  - `vj_vm_verify_straight.hsaco`: `max vgpr=63`, `0` SGPR spills, `0 B` private spill, `23,912 B < 24,576 B`, `lds_dword=0`
  - `vj_vm_verify_w4.hsaco`: `max vgpr=64`, `0` SGPR spills, `0 B` private spill, `23,976 B < 24,576 B`, `lds_dword=0`
  - `vj_vm_verify.hsaco`: `max vgpr=64`, `0` SGPR spills, `0 B` private spill, `23,588 B < 24,576 B`, `lds_dword=0`
- **EQ1/EQ3 & Privacy Gate (`VEGAJET_HSACO_DIR=/srv/dev-bulk/vj-universal/gpu-gate/hsaco tools/check_eq1_eq3_gates.sh`):** PASS (`25/25` kernels, `PRIVACY AUDIT: PASS`).
- **CPU Test Suite (`ctest --test-dir build-cpu`):** `332/336` PASS (`0` regressions; only the 4 pre-existing failures from `ad1fda6`).

---

## 4. Known Notes & Next Steps on Resume

1. **Optional quick confirmation (paused):** Re-run the `n=256` live HTTP benchmark (`serve --universal --tp 1 --dp 3 --slots 18` with `12` and `18` concurrent clients) if you want an explicit `550–650+ agg tok/s` end-to-end HTTP number logged alongside the `469.3 agg tok/s` (`n=128`) number.
2. **Pre-existing observation (not Track 1):** On `TP=1` with `VEGAJET_DENSE_W4=1 VEGAJET_MTP_K=0`, the `M=1` straight kernel (`vj_vm_straight_w4.hsaco`) produced garbled tokens (`void longest_increasing_subsequence(std::vector**–**;`) while `step_decode_batch` (`vj_vm_verify_straight_w4.hsaco`) produced clean, coherent C++20 output. Worth checking if `TP=1` non-batched `M=1` straight needs a fix later.
3. **Commit checkpoint:** Working tree on `feat/universal-engine` has uncommitted Phase 6 + Phase 7 Track 1 changes — ready to review/commit before starting **Track 2 (Read `TP=3` Prefill → `2,000+ tok/s`)** or **Track 3 (Single-Stream `TP=3` Write → `450–550+ tok/s`)** from [PHASE7_EXECUTION_PLANS.md](PHASE7_EXECUTION_PLANS.md).
