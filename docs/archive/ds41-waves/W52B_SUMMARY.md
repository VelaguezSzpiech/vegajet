# W52B — raw WO-B / BAR0 overlap (offline candidate)

`VJ_DS41_RAW_WOB_AR_OVERLAP=1` opts into the scalar SOL V2 schedule and replaces its adjacent raw WO-B / SOL mega packets on TP3. Fast prefill, verify and DSpark are excluded. There is no extra packet, HBM partial write or new per-token epoch upload. The producer reads the matching `ArTileDesc.epoch` word from the normal step upload. The receiver retains the existing host/device direct-kernarg mirror. Both packets have SYSTEM scope; only the receiver advances the logical collective stream. The plan retains the nominal partial VA for binding/preflight.

## Schedule and ordering

- One group per 128-row tile, 40 groups. Stage A computes the original per-half-wave ordered W4A4 dot, narrows with the BAR0 FP16 RN-even conversion and writes 16 contiguous 16-byte vectors per destination into the `(epoch & 1)` bank. All waves drain, then the leader fences and publishes. No producer polls peers. On the 3072-column path three vector weight loads precede the first compiler VMEM wait.
- Stage B waits with the shared bounded, wrap-safe BAR0 acquire, reduces in rank order, updates H and stages collapse. Only the original bounded H handoff remains, now in a 40-WG grid. Of the 24 mix writers, the first 18 to publish also process router groups 16–33. The last runs Sinkhorn and never owns router rows. Groups 24–39 process router groups 0–15 directly. The resulting 34 × 8 router waves never wait on a router producer. Both 32-lane bands fetch weights; the low band accumulates the two dot8s in order. The two waves per expert merge at the original XOR-32 addition, **not** by summing split-K partials. The last router arrival selects Top-6 without polling. As in SOL V2, the live boundary emits FP32 and GU owns Q8 quantization.
- Wave counts below are **launch geometry**, not observed counters. The baseline uses 320 × 256 (1280 waves) and 58 × 256 (232 waves, 136 doing router work). Forty WGs can occupy at most 40 of 60 CUs at once. More router waves are not a guarantee of higher bandwidth or lower latency.

| gfx906 symbol | WG × threads | Waves | VGPR | LDS B | Code B | Hidden offset B |
|---|---:|---:|---:|---:|---:|---:|
| `vj_ds41_raw_wob_bar0` | 40 × 512 | 320 | 34 | 2952 | 2680 | 96 |
| `vj_ds41_raw_mega_recv` | 40 × 512 | 320 | 35 | 5496 | 12648 | 272 |
| `vj_ds41_raw_wob_bar0_w4` (control) | 40 × 256 | 160 | 34 | 2952 | 2680 | 96 |
| `vj_ds41_raw_ar_hc_recv` (control) | 40 × 256 | 160 | 31 | 376 | 8680 | 272 |
| `vj_ds41_raw_router_272` (control) | 68 × 256 | 272 | 33 | 4612 | 4112 | 272 |

Strict gate: zero scratch/spills, flat ops, LDS-direct dword loads or `s_bfe_i64`. `--audit` reports drains OK, zero hazards, **advisory low aggregate x4/wait** (0.57 / 0.36 / 0.57 / 0.39 / 0.43 respectively); not a `--require-audit-pass` result. The producer ISA has three `global_store_dwordx4 ... glc slc`, `vmcnt(0)` and `lgkmcnt(0)` before `s_barrier`, and `buffer_wbinvl1_vol` before the flag stores. The receiver uses `glc slc` polls and an acquire invalidate. Static inspection is not evidence of remote ordering on silicon.

## Coordinator screen

Under the normal rig lease only, run `build_w52b/vj_bench_raw_wob_ar_overlap build_w52b/hsaco` on logical Card 0. The eight 240 ms timing windows exclude setup, byte checks and the last in-flight sweep. The screen rotates 16 W4, HC and BF16 images, simulates two ready nonzero peers, compares both banks and all three destinations and checks that the retired partial remains poisoned. It reports full pairs and consumer-only times, including the split consumer's 2× threshold. The 4-wave and split controls are **not** selectable live. Loopback does not measure PCIe or rank skew. Check TP3 token IDs, sticky status, epoch/reset behavior and RAS before judging live speed. No GPU measurements or token parity are claimed here.
