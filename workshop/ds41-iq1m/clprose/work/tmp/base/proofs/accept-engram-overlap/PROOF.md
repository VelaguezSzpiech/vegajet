# Proof: accept-engram-overlap (Layer-0-Before-L1 + L1->L14 Split + 1-Thread `io_uring` Engram Reader)

## Root Cause (UPDATE 126 + `spec_trace_m9_p12b.log` + `dspark/trace-commit1.log`)
1. With `kEngramAhead` (bit 2, `0x4`) enabled in `VJ_FLOW_OPT`, `step_flow_m6()` synchronously calls `load_engram(1)` and `load_engram(14)` **before** `flow_m6_begin_fast()` starts Layer 0 on the 3 MI50 GPUs. All three GPUs sit completely idle while waiting for all 576 `O_DIRECT` SSD reads (288 for Layer 1 + 288 for Layer 14) on `nvme2n1` (INTENSO SSD, ~98k random-read IOPS ceiling -> ~6.0 ms on a quiet drive, ~20 ms under concurrent model loads).
2. Even after decoupling `DiskRows` layer slots (`b7f75c87`), queuing all 240 Layer-1 draft reads and 240 Layer-14 draft reads together lets Layer-14 reads contend on `nvme2n1` with the tail of Layer 1, and waking 64 `pread` worker threads creates lock-convoy / scheduler jitter across CPU cores while the GPU engine runs.

## Quiet-Drive CPU Benchmark (`nvme2n1 busy=0.0%`, 12 reps x 6 cold rows, `bitEq=1`)
Measured via `accept/work/bench_engram_uring` and `accept/work/bench_engram_uring2` (overlap = anchor prefetched 2.5 ms ahead during draft + 0.9 ms GPU Layer 0 + 10.0 ms GPU Layers 1..13):
- **64 `pread` threads, immediate 576 reads (matches `kEngramAhead=1`)**: `5,978 us` (submit `19`, L1 `3,515`, L14 `2,433`).
- **64 `pread` threads, overlap L1+L14 together**: `2,099 us` (submit `18`, L1 `2,018`, L14 `43`).
- **`io_uring` 0-thread 1-submit(576) on main thread**: `5,996 us` immediate (`submit=3,386 us` — blocks caller in kernel `blk_mq_get_tag()` on `nr_requests=255` before Layer 0 can start!); `2,585 us` overlap (`submit=2,474 us`). Dropped.
- **`io_uring` 1-thread (`qd=128`, `IORING_REGISTER_FILES`), immediate 576**: `5,844 us` (`submit=7 us`, L1 `3,578`, L14 `2,341`).
- **`io_uring` 1-thread (`qd=128`), overlap L1+L14 together**: `2,185 us` (`submit=8 us`, L1 `2,162`, L14 `8`).
- **`io_uring` 1-thread (`qd=128`), Layer-0-before-L1 + L1->L14 split**: **`1,764 us`** (`submit=11 us`, L1 `1,747 us`, L14 `12 us`).
  - **Net CPU-measured saving**: `5,978 - 1,764 = 4,214 us/step` (conservatively booked as `4,000 us/step` = `100 us/layer` across 40 layers; 65 threads -> 1 thread; zero external library dependencies).

## Exactness & Telemetry (UPDATE 126 Points 4 & 5)
- `EngramRows` decodes identical E4M3FN/E8M0 bytes from `O_DIRECT` aligned windows (`bitEq=1` verified against `mmap` reference across all 6 rows x layers `{1, 14}`).
- Opt-in via `VJ_ENGRAM_IO_URING=1` (default `pread64` path unchanged; automatic fallback to `pread64` if `io_uring_setup` is unavailable).
- `tools/iq_spec_decode.hpp` logs per-step Engram wait (L1/L14/total), Engram bytes, and `/proc/diskstats` `nvme2n1` drive wait (`rd_ticks`) and drive busy share (`io_ticks / wall_ms`) before and after every arm/run.
