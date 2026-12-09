# Phase 7 Execution Plans — 2,000+ tok/s Read & 450–550+ tok/s Write (`3× MI50`)

**Date:** 2026-12-08  
**Branch:** `feat/universal-engine`  
**Hardware:** `3× AMD Instinct MI50 32 GB` (`gfx906`, `tp_weights = 34.6% / 30.7% / 34.7%`)  
**Golden Baseline Doc:** [UNIVERSAL_SPEED_OF_LIGHT_PLAN.md](UNIVERSAL_SPEED_OF_LIGHT_PLAN.md)  
**Verified Starting Point (`Qwen4-35B-A3B-UD-Q4_K_XL`, `VEGAJET_DENSE_W4=1 VEGAJET_FR_SPEC_ROWS=32768`):**
- **Read (Prefill):** `TP=3` `pp2041` = **`921.7 tok/s`** (`553.5 ms` / 512-tok chunk); `TP=1` `pp511` = **`700.6 tok/s`** (`DP=3` agg ≈ **`2,102 tok/s`**). `VEGAJET_PREFILL_W4A4=1` is currently a `-25%` regression (`604 tok/s` vs `810 tok/s`).
- **Write (Decode, C++64):** `TP=3` `K=1 (M=2)` = **`135.4 tok/s`** (`12.55 ms/step`, `gpu=12.12 ms`); `TP=3` `K=4 (M=5)` = **`94.6 tok/s`** (`21.19 ms/step`, `gpu=19.83 ms`, `+7.7 ms` MoE expert-union explosion); `DP=3` (`--tp 1 --dp 3`, `K=1`) = **`123.0 tok/s/card`** (**`~369 agg tok/s`**).

**Execution Order:**
1. **Track 1 (FIRST):** Write `DP=3` Continuous Batching → **`550–700+ agg tok/s` Write** (`+ 2,100+ agg tok/s` Read).
2. **Track 2:** Read `TP=3` Prefill → **`2,000+ tok/s` Single-Request**.
3. **Track 3:** Single-Stream `TP=3` Write → **`450–550+ tok/s`** (Verify Floor + MoE Union Bound + DFlash2).

---

## Track 1 (EXECUTE FIRST): Write `DP=3` Continuous Batching → `550–700+ agg tok/s`

### Why First
- `DP=3` (`--tp 1 --dp 3`, zero PCIe BAR0 AllReduce) is **already at `~369 agg tok/s`** at `B=1`/card (`123.0 tok/s/card`) and **`~2,102 agg tok/s` Read** (`700.6 tok/s/card`).
- Each MI50 has **`~13.1 GiB` free VRAM** (`32.0 - 18.88 GiB` Dense W4 `TP=1` weights). One sequence slot at `ctx=4096` needs only **`~222 MiB`** (`160 MiB` FP16 KV across 10 GQA layers + `60 MiB` GDN state + `2 MiB` conv ring across 30 GDN layers). `B=4..8` slots/card uses only `0.9–1.8 GiB`.
- `vj_vm_verify_straight.hip` **already** executes `M=1..12` weight-once super-kernels (`80/81` launches, `0 B` spill, `<= 63` VGPRs) for all 40 MoE layers, all dense linear projections, all HC ops, and LM Head argmax—100% token-independent!

### Architecture & Exact Changes

#### 1.1 Per-Slot State Allocation in `core/vm_engine.hpp` & `core/vm_engine.cpp`
- Add `uint32_t max_batch_slots = 1;` to `VmOptions` (default `1`; set to `slots_per_replica` `2..8` when `--slots > dp` or `VEGAJET_BATCH_SLOTS=B`).
- **KV Cache (`vm_engine.cpp:1000-1035`):**
  - Allocate `k_cache` and `v_cache` for `max_batch_slots * ctx` tokens (`slot s` occupies physical page `s`, with `page_tokens = ctx`, so `kv_dst = (s * ctx + pos) * kv_dim + lh * hd`).
  - Zero only the active slot's slice on slot admission (never wipe other live slots!).
- **GDN State & Conv Ring (`vm_engine.cpp` recurrent buffers):**
  - Reuse the existing `kMaxVerifySnap = 11` slot pool (`d->ple_pv` for `gdn_st` and `conv_snap` for `conv_ring`)—or ensure `max_batch_slots` contiguous slots exist per GDN layer so slot `s` lives at `base + s * slot_bytes`.
- **Per-Step Batch Slot Metadata Buffer (`batch_slot_meta_va`):**
  - Store a 96-byte struct `struct BatchSlotMeta { uint32_t slot_id[12]; uint32_t slot_pos[12]; };` at a fixed unused slot in `verify_straight_bar_va` (e.g., `d->bar_base` or a dedicated 128-byte buffer uploaded once per batched decode step alongside `tokens[0..B-1]`).
  - Pass `batch_seq_mode` via **bit 27 (`0x08000000u`)** of `cfg_sense` / `sense_cfg` (currently unused; `sense` only uses `1..2`).

#### 1.2 Multi-Sequence Mode in `ops/kernels/vj_vm_verify_straight.hip` (2 Surgical Edits)
- **Zero changes** to `vj_vm_moe_tp_verify_straight` and `vj_vm_head_verify_straight` (already token-independent for `M=1..12`!).
- **Edit A — `vj_vm_gdn_verify_straight` (`ops/kernels/vj_vm_verify_straight.hip:1974-2075`):**
  - When `batch_seq_mode == 1`:
    - In GDN Conv1d (`gemv_q8_verify_lds` mode `1`): token `m` reads/updates `conv_slot(slot_id[m])` instead of chaining `m-1 → m` on slot `0`.
    - In GDN Delta (`lines 2021-2073`): for each `m = 0..M-1`, load `s4` from `gdn_slot(slot_id[m])`, run 1 delta step, and store `s4` back to `gdn_slot(slot_id[m])`.
- **Edit B — `vj_vm_gqa_verify_straight` (`ops/kernels/vj_vm_verify_straight.hip:2194-2420`):**
  - When `batch_seq_mode == 1`:
    - In `QkNormRopeKv + PagedKvStore` (`line 2264`): `pos = slot_pos[m]`, `pos_f = float(pos)`, `kv_dst = (uint64_t(slot_id[m]) * d->page_tokens + pos) * kv_dim + lh * hd`.
    - In `FlashDecodeGqa` (`line 2300+`): token `m` attends to `t in [0 .. slot_pos[m]]` in `slot_id[m]`'s KV page (`uint64_t(slot_id[m]) * d->page_tokens + t`).
- **Layer 0 (`1/81` bytecode launch, `PLE+GDN`):**
  - Either lower Layer 0 into `verify_straight` (`81/81`), OR update `verify_gdn_delta` / `verify_ple_conv` in `vj_vm_verify.hip` to honor `batch_seq_mode` + `slot_id[m]`.
- **ISA Gate:** Recompile `vj_vm_verify_straight_w4.hsaco` & `vj_vm_verify_straight.hsaco` and verify `0 B` private spill, `0` SGPR spills, `VGPR <= 64`, `.text < 24,576 B`, `lds_dword = 0`.

#### 1.3 Replica-Level Continuous Batching Loop in `core/vm_engine.cpp` & `cli/universal_cmd.cpp`
- Add `VmEngine::step_decode_batch(replica_id, const BatchSlotStep* items, uint32_t B, int32_t* next_tokens, std::string* why)` that:
  1. Looks up PLE + embeddings for all `B` tokens in one batch (`MADV_WILLNEED`),
  2. Uploads `B` token embeddings + `BatchSlotMeta { slot_id[0..B-1], slot_pos[0..B-1] }`,
  3. Runs `verify_straight` with `M = B` and `batch_seq_mode = 1`,
  4. Reads back `B` greedy/sampled next tokens from `batch_toks_va` (`0.01 ms`).
- Wire a per-replica `ReplicaBatchWorker` (or `sched::ServeLoop` / `core/cont_batch.hpp`) inside `VmEngine` (or `cli/universal_cmd.cpp`):
  - **Prefill admission:** New requests prefill into a free slot `s` (`prefill_chunk` targeting slot `s`'s KV/GDN buffers, chunked at `M=256..512` between decode steps so active decode streams stay low-latency).
  - **Batched decode:** Every step runs all `B` decoding slots (`1 <= B <= max_batch_slots`) in a single weight-once `step_decode_batch` call. When `B == 1`, optionally fall back to single-stream `K=1` MTP spec decode so `B=1` latency stays at `123 tok/s`!
  - **CLI & Serve:**
    - `vegajet serve --universal --tp 1 --dp 3 --slots 12`: `3` replicas × `4` slots/replica = `12` concurrent HTTP streams.
    - `vegajet run --universal --tp 1 --dp 3 --batch 4` (or `--slots 12`): deterministic swarm benchmark running `B` concurrent sequences per replica and asserting **bit-exact token parity** against `B=1` single-sequence decode!

### Verification & Success Gates (Track 1)
1. **Bit-exact parity:** `B=2, 4, 6, 8` batched decode outputs must be **100% token-identical** to `B=1` greedy decode on identical prompts and mixed-length prompts (different `pos[m]` per slot!).
2. **ISA & CPU gates:** All 60 `.hsaco` gates PASS, `tools/check_eq1_eq3_gates.sh` PASS, `ctest --test-dir build-cpu` 0 regressions.
3. **Live `3× MI50` Benchmark Targets:**
   - Single card (`--tp 1 --batch 4`): `123 tok/s → 190–240 tok/s` (`+55%–95%`).
   - 3× MI50 (`--tp 1 --dp 3 --batch 4`, 12 concurrent streams): **`550–700+ agg tok/s` Write** (and **`2,100+ agg tok/s` Read**).
   - Live HTTP `serve --universal --tp 1 --dp 3 --slots 12` with 12 concurrent clients: **`500–650+ agg tok/s`** end-to-end.

---

## Track 2: Read `TP=3` Single-Request Prefill → `2,000+ tok/s`

**Target:** Cut `512`-token chunk wall time from **`553.5 ms` (`921.7 tok/s`) → `≤ 256 ms` (`≥ 2,000 tok/s`)** on `TP=3`.

Every step maps directly to the measured `VJ_VM_BATCH_SYNC=1` buckets:

| Step | Target Bucket (Measured) | Exact Action | Files | Expected Savings |
| :--- | :--- | :--- | :--- | ---: |
| **2.1** | Sequential `batch_gdn` (`70.5 ms`, `14.8%`) | Wire existing Chunked `C=16` WY GDN kernel into `VmEngine::prefill_chunk` | `ops/kernels/vj_prefill_gdn.hip`, `core/vm_engine.cpp` | **`-55 to -58 ms`** |
| **2.2** | FP32 `batch_ar` (`56.1 ms`, `11.8%`) | Wire existing INT8-quantized prefill BAR0 AllReduce (`4×` less PCIe P2P traffic) | `ops/kernels/vj_ornith_ar.hip`, `core/vm_engine.cpp` | **`-40 to -42 ms`** |
| **2.3** | Low-grid HC GEMMs (`65.5 ms`) + Conv (`23.6 ms`) + Glue (`46 ms`) | Split-K / tile-parallelize `grid=(5,16)` HC projections and `grid=(10,1)` conv across 60 CUs; fuse quant/norm epilogues | `ops/kernels/vj_vm_gemm.hip`, `core/vm_engine.cpp` | **`-65 to -80 ms`** |
| **2.4** | MoE Prefill (`97.0 ms`) + Dense `W4A8` (`106 ms`) + Host Build (`~78 ms`) | Profile & fix `VEGAJET_PREFILL_W4A4=1` regression (currently `+34%` slower) or wire `vj_prefill_dot8.hip` / `vj_prefill_moe_iq_lds.hip`; cache `rank_dispatches` templates per `M` to kill host rebuild overhead | `ops/kernels/vj_vm_gemm.hip`, `ops/kernels/vj_prefill_dot8.hip`, `core/vm_engine.cpp` | **`-100 to -130 ms`** |

**Projected Result:** `553.5 ms - ~280 ms ≈ 250–270 ms` / 512 tok → **`1,900–2,050+ tok/s` single-request `TP=3` Read** (strict `2/2` token parity vs `W4A8` baseline).

---

## Track 3: Single-Stream `TP=3` Write → `450–550+ tok/s`

**Target:** Lift single-stream `TP=3` decode from **`135.4 tok/s` (`7.39 ms/tok`) → `450–550+ tok/s` (`1.8–2.2 ms/tok`)**.

Because our `M=2` vs `M=5` audit proved that MoE expert-union explosion jumps verify time `+64%` (`12.12 → 19.83 ms`), **all three levers below are required together**:

1. **3.1 Cut Base Verify Step Floor (`12.12 ms → ~6.5 ms`):**
   - Fuse PCIe BAR0 AllReduce directly into `out_proj` and `MoE Down` epilogues in `ops/kernels/vj_vm_verify_straight.hip` (mirroring `vj_vm_straight.hip` / `ops/kernels/vj_ar_fused.hiph`) to eliminate 80 `tile_flag_sync` barriers and HBM2 round-trips.
   - Lower Layer 0 (`PLE+GDN`, currently `1/81` bytecode fallback) into `verify_straight` (`81/81`).
2. **3.2 Bound MoE Expert-Union Growth at `M=5..9` (`+7.7 ms → +2.5 ms`):**
   - Enable dynamic expert pruning (`VEGAJET_DEP_RATIO` / AutoCut tail-expert pruning across draft tokens) to cap unique active experts per layer.
   - Add Sub-4-bit (`IQ2`/`IQ3` + FWHT) MoE weight decoding in VGPRs into `v_dot8_i32_i4` to cut MoE HBM2 bytes `1.4×–1.7×`, keeping `M=6..8` verify at **`~9–10 ms/step`**.
3. **3.3 Wire Parallel Block Drafter (`K=6..8` in `~1.5 ms`):**
   - Wire `ops/kernels/vj_dflash2.hip` (DFlash2 / Companion SWA drafter) into `VmEngine` so `6–8` draft tokens are produced in a single `~1.5 ms` shot instead of sequential `blk.40` MTP (`0.58 ms × K`), lifting mean accepted tokens/step from `1.78` → **`5.0–5.5`**.

**Projected Single-Stream Math:** `5.2 accepted tok/step ÷ (9.5 ms verify + 1.5 ms DFlash2) = 5.2 / 0.011 s` = **`473 tok/s`** (up to `550+ tok/s` on code/repetitive workloads with SuffixTrie `K=11`).
