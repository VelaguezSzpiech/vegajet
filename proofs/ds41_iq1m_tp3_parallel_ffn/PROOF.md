# Proof: Parallel 3-GPU Async FFN Pipeline (Zero Intermediate Host Roundtrips)

All numbers are labeled **MEASURED**, **DERIVED**, or **ESTIMATE**.

## 1. Problem Identified in `4968164`
In `4968164`, `Ds41Iq1mEngine::run_layer_ffn_m1` looped `for (r = 0..2)` sequentially and called synchronous `run_shared_expert(r)`, `run_routed_m1(r, resident)`, and `run_routed_m1(r, cold)` inside the rank loop. Each synchronous call performed `upload_to_vram` (`dispatch_sync` + `wait_idle`), enqueued kernels, called `submit_batch` + `wait_idle`, and called `download_from_vram` (`dispatch_sync` + `wait_idle`). This caused three compounding losses on 3x MI50:
1. **3x FFN compute serialization**: ranks 0, 1, and 2 executed sequentially instead of concurrently.
2. **~27 blocking host waits per layer** (`1,080` per token) for `x_in`, `slots`, and intermediate `y_out` transfers.
3. **Broken overlap on ranks 1 & 2**: waiting for rank 0's cold SDMA leases before launching shared + resident compute on ranks 1 and 2 eliminated 2/3 of the SDMA-behind-compute overlap window.

## 2. Candidate Architecture
Add a 5-method async FFN pipeline on `ComputeBackend` (with default synchronous fallback for `CpuTp3Backend`) implemented in `KfdTp3Backend`:
1. One 256 KiB `alloc_userptr_pinned(..., map_all_gpus = true)` staging buffer holds per-rank `x_in` (20 KB), `res_slots` (192 B), `cold_slots` (192 B, disjoint from `res_slots`), and `y_out` (20 KB).
2. **`ffn_begin_async(r, H, x_in)`**: CPU `memcpy`s `x_in` into rank `r`'s pinned staging slot and enqueues an **async** `kfd_memcpy_u32` into VRAM `sc.x_f32` (and quantizes `x_q` once if Q8-fast) — **0 `wait_idle` calls**.
3. **`ffn_enqueue_shared(r, ...)` + `ffn_enqueue_routed_m1(r, ..., is_cold=false)` + `ffn_submit_async(r)`**: executed in a loop across all 3 ranks `r = 0, 1, 2` BEFORE waiting on cold leases. All 3 MI50 GPUs run shared + resident FFN **in parallel** while all 3 PCIe SDMA queues copy cold experts from RAM **in parallel**.
4. **Cold phase**: after waiting on cold leases, CPU `memcpy`s `cold_slots[r]` into the disjoint pinned `cold_slots` slot, enqueues async `kfd_memcpy_u32` + cold GU + cold Down (`add_to_out = started`, `barrier = true` — hardware AQL barrier waits for resident phase on GPU with **0 host syncs**), and rings doorbell on all 3 ranks.
5. **`ffn_finish_download(r, H, y_out)`**: enqueues async `kfd_memcpy_u32` (`sc.y_f32` -> pinned `y_out[r]`), calls `submit_batch(r)` + `wait_idle(r)` ONCE per rank across the 3 concurrent GPUs, and `memcpy`s `20 KB` to `y_out`.

## 3. Arithmetic (DERIVED)
- **FFN HBM compute savings**:
  - `922.8 MB/rank/token` (`40 × (8.11 MB shared + 14.96 MB routed)`) at `787 GB/s` concurrent HBM (**MEASURED**, UPDATE 10) = `1,173 us/rank`.
  - Serialized 3 ranks: `3 × 1,173 = 3,519 us`. Parallel 3 ranks: `1,173 us` -> **`-2,346 us/token`**.
- **Host sync / roundtrip savings**:
  - `1,080` blocking waits/token -> `40` overlapped waits/token (`-1,040` waits × `~5.1 us` **ESTIMATE** = **`-5,280 us/token`**).
- **Combined**: `29,500 us` (realized serialized baseline) `- 7,626 us` = **`21,874 us`** (**FORECAST** at 26.7% random miss). Does NOT double-count `ds41_iq1m_runtime_overlap`; it realizes the parallel TP3 overlap that `ds41_iq1m_runtime_overlap` assumed.

## 4. Refutation Criteria
Refuted if card-measured parallel 3-GPU async FFN dispatch saves `< 3.0 ms/tok` (or `< 1.5x` FFN wall-time speedup) vs serialized per-rank FFN dispatch on 3x MI50, or if async GPU-resident accumulation diverges from exact FP32 reference beyond `1e-4` relL2.
