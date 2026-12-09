# Measured silicon limits

These are rig observations, not defaults. Recalibrate on the installed topology and clocks. For parallel sharding, the ideal transfer floor is `max(rank_bytes / rank_GB_per_s)`, not total bytes divided by a single card's bandwidth.

| Probe | Measurement | Scope |
|---|---:|---|
| Peak pure HBM2 stream, 480 workgroups | **955.38 GB/s per card** | Measured on one gfx906 MI50 (GPU 0); [probe](../archive/plan/UNIVERSAL_SPEED_OF_LIGHT_PLAN.md#5-live-execution-status--measured-progress-featuniversal-engine). Not a measured value for every card. |
| `mubuf_x4_nt`, 256 MiB | 857.0 / 761.1 / 857.2 GB/s | Separate three-card calibration at the recorded 150 W cap; [capture](../archive/HANDOFF_2026-12-09.md#3-measured-mi50-silicon-ceilings-2026-12-09-microbenchmark). Not the peak ceiling. |
| BAR0 peer all-reduce, FP16, 6 KiB, TP=3 | 12.09 µs best, 12.12 µs mean | 64 rounds, zero verification errors; [probe](../qwen4_deep_telemetry_audit.md#2-platform-read-only-probes) |
| 25 GiB streaming span | 816 / 715 / 819 GB/s | Older calibrated read probe with TLB pressure on the same GPU class; [probe](../qwen4_deep_telemetry_audit.md#hbm2-read-probe-vj_qwen4exp_gpu-none---hbm-probe-gbs-25-mhz-gpu-clock-calibrated-against-host) |

The 24,576-byte per-kernel gate is a software budget, not a measured hardware ceiling. Effective bandwidth from estimated bytes is not a hardware counter.
