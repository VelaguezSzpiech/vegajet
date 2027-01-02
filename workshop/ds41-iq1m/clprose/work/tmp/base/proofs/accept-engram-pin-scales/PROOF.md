# Iron Rule Proof: `accept-engram-pin-scales` (Opt-in Layer-1 Engram Scale Pinning + `io_uring` `qd=192` / `READ_FIXED`)

## 1. Problem (MEASURED)
- Even after `accept-engram-overlap` (`397990b7` + `d4b4e5bd`, which cut 6-row Engram stall from `5.02 -> 2.14 ms` on `mega12` by starting GPU Layer 0 before Layer 1 and splitting Layer 1 from Layer 14), **Layer-1 Engram `O_DIRECT` disk wait is still `2.07-2.15 ms` on every 6-row step** (`prose1 2.14`, `prose_p512 2.07`, `prose2 2.08`, `code1 2.15 ms` in `c2_v3_engram_m12.log`, `c3_engram_p2c1_m12.log`, `c4_genplace_p2c1.log`) and **`0.60-0.81 ms` on every 1-row plain/skip step**.
- Inspection of `model-00047-of-00048.safetensors` (`layers.1.engram.embed.*`) and `core/offload/ds41_engram_rows.hpp` exposes why:
  - `layers.1.engram.embed.weight`: `[384,006,168, 256]` `F8_E4M3` = `98.31 GB` (24 random 512 B `O_DIRECT` reads/token).
  - `layers.1.engram.embed.scale`: `[384,006,168, 8]` `F8_E8M0` = **`3.072 GB` (`2.861 GiB`)** (24 random 512 B `O_DIRECT` reads/token).
  - **Exactly 50.0% of all Layer-1 NVMe random IOPS (`144/288` on M6, `120/240` on 5 draft rows, `24/48` on M1)** are spent reading **8 bytes** of scale from a `2.861 GiB` tensor — while the 62 GiB host has `~30-40 GiB` of free RAM alongside the loaded model (`registered_host=17.87 GB`, `embedding_host=0.46 GB`).
  - Furthermore, `240..288` reads exceed both `kUringMaxQd=128` and `nvme2n1`'s hardware `nr_requests=255`, forcing multi-wave submission; cutting to `120..144` reads fits completely inside ONE single `io_uring` / NVMe queue wave!

## 2. Alternatives Compared in Cycle 7 (LOOKUP)
1. **`DP-TREE6` + suffix-in-tree (`all16_traces.pt`, 16 captures)**: `+0.0%..+0.1%` at `mega12`/`mega13`, `+1.7%` (`162 us`) at `GOAL_CONC`, `-0.7%` at `GOAL_LIN`, suffix `+0.0%`. **Dropped (`<200 us`).**
2. **Deferred batched `Tp3Body::commit()` (`all16_traces.pt`)**: `+0.4-0.5 tok/s` (`~50-90 us`) prose, `-0.5 tok/s` code. **Dropped (`<200 us`).**
3. **2-gram / per-hash-ID Engram weight cache**: 2-gram weights = `32.77 GB` (exceeds safe RAM budget), per-hash-ID LRU hit rate on `prose_p512` is only `5.6%` (`~110 us`). **Dropped (`<200 us`).**
4. **Pin `layers.1.engram.embed.scale` (`2.861 GiB`) in host RAM + 1-thread `io_uring` `qd=192` + `IORING_REGISTER_BUFFERS` (`READ_FIXED`)**: eliminates 50.0% of all Layer-1 NVMe IOPS universally across every prompt, domain, language, and row width (`M=1..6`), 100% bit-exact (`bitEq=1`), zero GPU kernel changes. **Selected.** (Layer 14 wait is already `0.04 ms` behind GPU Layers 1..13, so pinning Layer 1 only captures ~99% of the speedup at half the RAM; `VJ_ENGRAM_PIN_SCALES=2` remains available if both layers are ever wanted.)

## 3. Mechanism & Safety (Opt-in `VJ_ENGRAM_PIN_SCALES=1`, Default OFF)
- At `EngramRows::open()`, when `VJ_ENGRAM_PIN_SCALES=1` (or `2`), verify `/proc/meminfo` `MemAvailable >= 8 GiB` and `pl.scale_off + pl.rows * 8 <= pl.len` (UPDATE 139 buffer-bounds check), sequentially read `3,072,049,344` bytes (`~1.99 s` once at startup), then immediately `posix_fadvise(POSIX_FADV_DONTNEED)` so the OS page cache holds zero duplicate copy.
- In `prefetch_batch_layer()`, for a pinned layer, copy the `24 × 8 = 192` bytes of scale directly into `compact_` (`< 1 us`) and queue ONLY the `24` weight `ReadOp`s (`rec.remaining = 24` instead of `48`). Zero changes to `decode_packed()`, `worker_loop()`, or `decode_map()`.
- In `uring_loop()`, bump `kUringMaxQd` `128 -> 192` (`<= nr_requests=255`) and register `slab_` via `IORING_REGISTER_BUFFERS` (`IORING_OP_READ_FIXED`, clean fallback to `IORING_OP_READ` if `RLIMIT_MEMLOCK` refuses).
- Add `EngramRows::reset_cold()` + `set_use_pinned_scales(bool)` so `iq_spec_decode --spec` drops OS page cache and decoded caches between arms while keeping the pinned scale buffer loaded across same-load A/B arms.

## 4. Measured Real-`nvme2n1` CPU Benchmark & Forecast
- `accept/work/bench_engram_pin_scales.log` (quiet `nvme2n1`, cold cache, 25 interleaved A/B reps, `12/12 bitEq=1`):
  - `M6_spec` (5 draft rows, `L0=800 us`): `1,904 -> 878 us` (**`-1,026 us`** even with 0-thr blocking submit `360 us`; inside 1-thr async `io_uring`, expected **`~500-650 us`, saving `1,250-1,400 us/step`**).
  - `M6_full` (6 rows, `L0=800 us`): `2,414 -> 1,141 us` (**`-1,274 us`** 0-thr; **`~1,550 us`** 1-thr async).
  - `M3_spec` (2 draft rows, `L0=500 us`): `842 -> 308 us` (**`-534 us`**).
  - `M1_skip` (1 row, `L0=350 us`): `493 -> 138 us` (**`-355 us`**).
- Booked conservatively in Iron Rule: **`-1,200 us/step`** (`-30 us/layer × 40`, `mechanism="less_work"`, `block=["host"]`).

## 5. Refutation Criteria
Refuted if on a quiet `nvme2n1` (`<5%` external busy) 3-card `mega13` same-load A/B (`pin_scales=0` vs `pin_scales=1`), Layer-1 scale pinning fails to cut Layer-1 NVMe IOPS by ~50%, fails to cut median 6-row Engram wait by `>=0.8 ms/step` (and 1-row plain/skip by `>=0.25 ms/step`), or produces any bit difference vs unpinned (`bitEq != 1`).
