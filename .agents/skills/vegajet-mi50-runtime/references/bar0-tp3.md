---
name: vegajet-bar0-tp3
description: MI50 TP=3 sharding, BAR0 ordering and sticky aborts, AQL limits, cold-load admission and safe drain.
---

# 3× MI50: admit, synchronize, drain

## Cold loads (coordinator only)
- Require an owner lease, fresh guard and continuous monitoring. Stop on TRIPPED/HOLD, missing sensors, bad pages, UE/DE, TMem ≥65°C before load or ≥75°C running. Stay below 200 W/card.
- Verify `amdgpu.cwsr_enable=0`, MemAvailable ≥40 GiB, system swap used = VmSwap = 0. `vm.swappiness=0` does not prove zero swap. Check the actual model mount; fstab `nofail` permits boot without it.
- Pause workers by explicit PID. No builds, packer or heavy I/O during cold uploads or long-context runs. Userptr eviction can strand BAR0 peers and wedge PCIe during reset.
- `pre_gpu_armor.sh`: only with owner approval for desktop I/O noise, `ARMOR_ALLOW_DESKTOP_PSI=1` skips PSI thresholds only. Disk traffic must still be <128 MiB/sample. Never bypass competitors, guard, memory or sensor checks.
- Wait ≥40 s after confirmed drain. One cold load per admission; reuse a hot socket. Repeated uploads have lost telemetry on `48:00.0`.
- Hard ceiling `--arena-gib 30.2` per rank. Budget alignment, copies and outside buffers. Start new prefill paths at ≤512 tokens. No unproven FAST_PREFILL or KFD DSPARK_Q2_EXPERTS.
- Busy at ~922/350 MHz on 48/0c: stop admission and inspect DPM; sleep is no guarantee. Check the 48 `TemperatureVrMem1` sensor fix before blaming kernels.
- INT/TERM/USR1 → finish TP group → prove every AQL and SDMA queue idle → mark end. On uncertain drain leave PENDING for owner. Never force-kill resident waves.

## BAR0 push and failure handling
- Use COH-WC FP16 payload and UC `hipHostMallocCoherent` flags. Avoid in-band tags, INT8 at M=1 and VRAM flags. For vectorized M>1 AR use 40 tiles, 16×`uint4` bursts and `float4` HC updates.
- Drain stores, synchronize the WG, then have the publisher issue `s_waitcnt vmcnt(0)` and `__threadfence_system()` before the epoch flag. Keep SYSTEM handoffs; use AGENT for local packets.
- Poll `(int32_t)(flag - epoch) >= 0` with timeout and sticky abort, never equality. Acquire with `buffer_wbinvl1_vol` before payload reads. Reset epochs before `1 << 29`.
- Scalar HC: `leader_wait(..., nullptr)` ignored sticky abort. One late peer could repeat 2 s waits beyond the 10 s host deadline. Pass `IoBlock.status` for polling; retain caller `atomicOr(2)`. Never write `status[11]` on a one-word ABI.
- Sample the abort verdict once and broadcast through LDS with a WG barrier before returning. Independent wave reads can split the WG at the next barrier.
- A host timeout identifies a waiter, not the initiating fault. Record each rank’s phase, position, last packet and first failed flag/site/epoch. Do not extend timeouts or infer the culprit from rank order.
- Ring stride `[peer][tile & 63] * 16`; reject >64 AR tiles or failed `rx_fits`. Split AQL in lockstep below 2,048 packets including barriers. Reject zero VA, partial WGs and ELF/kernarg mismatches.

## Sharding
- Address by PCIe BDF `0c:00.0`, `45:00.0`, `48:00.0`, never `cardN`. Gen3 x8 on 45 affects P2P, not HBM. Split evenly; use `tp_weights` only for remainders (32→11/10/11, 8→3/3/2).
- At d=2560 use 48-row tiles; wider grids underfill 60 CUs. Combine `lm || sd` in one ordered AR. Keep TP=3 at M=1; EP=3 showed 1.37× skew.
- gfx906 training: FP16 GEMM, FP32 reductions and masters, never BF16 GEMM.
