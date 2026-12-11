# Qwen4-35B-A3B on 3× MI50: deep telemetry audit and HBM2 roofline breakdown

> Historical measurements from 2026-12-04; clocks, power caps, topology and thermal policy have since changed. For the current rig see `docs/RIG_POLICY.md`.

Branch `feat/qwen4exp-native`, measured from `cd03dd3` plus the instrumentation in this commit
(`--hbm-probe`, per-stage `VJ_Q4_TIMELINE`, weight-byte accounting). Runner: `vj_qwen4exp_gpu`. Date: 2026-12-04.
GPU indices are KFD order (gpu0, gpu1, gpu2). Every number below comes from a logged run; estimates are marked.

## 1. Bottom line

- **Decode is dispatch-bound, not bandwidth-bound.**
  - Plain M=1 decode on UD-Q8_K_XL (3 cards, 13/14/13 layer pipeline) streams **3.58 GB of weights per token**. At
    the measured roofline that takes **3.65 ms**. The GPUs spend **17.2 ms** (sum over the pipeline), so they reach
    about **21 % of roofline**.
  - The other ~13.5 ms is fixed cost spread over **~1,542 dispatches/token**: about 8.8 µs per dispatch of launch,
    ramp, tail and under-filled grids.
- **The hardware is healthy and not the limit.**
  - All 3 cards stream at their solo speed simultaneously (no PCIe, fabric or SMU droop).
  - The GEMV-shaped read pattern reaches **~1,017 GB/s** on gpu0 and gpu2 (908 on gpu1).
  - The LM head, our one large dispatch, already runs at **947 GB/s**.
- **Host time is small:** wall minus GPU sum is +0.41 ms per token (cross-card hops, enqueue).
- **Data integrity:** a NaN weight scale reported earlier as a model-file defect came from a **corrupted host-memory
  copy of the model**. The files hash-match Hugging Face, and the host has non-ECC RAM. See §2.
- **Priority correction to the plan:** TP=3 alone will **not** speed up decode while it is dispatch-bound.
  - Under TP every card runs every layer's (sharded) dispatches.
  - The per-token dispatch chain stays ~1,540 × ~9 µs, plus ~80 all-reduces × 12.1 µs.
  - So dispatch collapse (fusion, larger grids) must come first; TP=3 multiplies bandwidth only after that.

## 2. Platform (read-only probes)

| Item | Measured |
|---|---|
| PCIe link, all 3 cards and upstream bridges | Gen4 16 GT/s x16 (idle and sampled every 5 s under load; no downtraining seen) |
| MaxPayload / MaxReadReq | 256 B / 512 B; RlxdOrd+, ExtTag+, 10-bit tags on |
| ACS | all disabled on the GPU ports (P2P not redirected) |
| Host | 1 NUMA node, Threadripper 1920X, 62 GiB, `iommu=pt` |
| Memory clock | gpu0 / gpu2 1140 MHz (fclk 1278), gpu1 **1000 MHz** (fclk 1080, stock override) |
| DPM | `power_dpm_force_performance_level = high` on all cards, profile BOOTUP_DEFAULT |
| Power cap | 175 W on every card (readback 175000000 µW) |
| RAS (gfx, hdp, mmhub, pcie_bif, sdma, umc) | 0 UE / 0 CE / 0 DE on all cards, before, during and after every window |
| PEER_BAR_P2P all-reduce, TP=3 FP16, 6 KiB/AR | **12.12 µs mean, 12.09 µs best, verify_errs = 0** (64 rounds × 3 ranks). No INT8 mode in `bench --bench-ar` |

### HBM2 read probe (`vj_qwen4exp_gpu none --hbm-probe`, GB/s, 25 MHz GPU clock calibrated against host)

| Pattern | gpu0 solo | gpu1 solo | gpu2 solo | All 3 at once, sum |
|---|---:|---:|---:|---:|
| Stream, 1 × 16 B load per lane in flight, 512 MiB, 240 WG | 930 | 811 | 933 | 2,647 |
| Stream, 8 loads in flight, 240 WG | 855 | 760 | 856 | 2,462 |
| Stream, 8 loads, 960 WG, non-temporal (glc slc) | 852 | 756 | 852 | 2,463 |
| Stream, full 25 GiB span (TLB pressure) | 816 | 715 | 819 | 2,343 (−4 %) |
| **GEMV shape: one wave per 2,048 B row** | **1,017** | **908** | **1,017** | **2,973** |
| Same, non-temporal | 1,030 | 920 | 1,030 | 2,978 (+1 %) |
| 1,024 B rows | 892 | 852 | 894 | 2,636 |
| 4,096 B rows, pitch 4,096 / odd-256 pitch 4,352 | 1,033 / 967 | 919 / 848 | 1,034 / 967 | 2,988 / 2,784 |
| 8,192 B rows, pitch 8,192 / 8,448 | 999 / 916 | 891 / 809 | 1,005 / 915 | 2,901 / 2,641 |

What the probe shows:
- **No simultaneous-load penalty.** Simultaneous equals solo within 1 %.
- **Anti-camping hurts this layout.** The odd-256 B pitch costs 6–9 %; contiguous rows are best, so do not apply it.
- **glc/slc does not matter:** +1 %.
- **Full-span VA clustering is worth only ~4 %.**
- **Row bytes per wave matter:** 1,024 B rows drop to ~890 GB/s.
- **Roofline used below:** 980 GB/s (mean of the three cards' GEMV-shape figures).

### SMU behaviour under decode (100 ms samples)

- **Limits not reached:** power during decode is 23–67 W average (single samples up to 206 W during the HBM
  probe, cap enforced as an average). Junction temperature peaks 64 °C, HBM 62 °C (limit 65 °C). Memory clock
  never left 1140/1000 MHz (0 samples below 900).
- **The shader clock sits at its 925 MHz floor much of the time** even with DPM `high`. Two causes are possible and
  not yet separated:
  - in the 13/14/13 pipeline each card idles ~2/3 of every token, and a sample on an idle card reads deep sleep;
  - each card's segment may start on a clock still ramping from deep sleep.
- **Run-to-run swing of the same binary** fits this unexplained variability: text tg128 69.1 tok/s, tg256
  56.8 tok/s, chat_code tg256 60.3 tok/s.
- **Proposed A/B (needs owner approval, it is a policy write):**
  - `DPM_POLICY=profile_peak` (gating off) against `high`;
  - sample `freq1_input` and `gpu_busy_percent` alongside.
  - TP=3 and N=1 keep every card busy and remove the idle-card case structurally.

### Data-integrity incident: corrupted model data in host memory

What was seen:
- **A NaN that came and went.** From about 16:30 to 19:14 every load read `blk.18.ffn_up_exps` (expert 248, row 448,
  block 29) with scale **0xfe82 (NaN)**. Sprint 1 recorded it as a model-file defect and added a zeroing guard.
- **Then it was gone.** From 19:21 every load, including the unchanged Step 2 binary, read **0x0ff8**
  (0.000486; 10 bits differ, so not a single bit flip). The greedy chat_code stream changed at token 92 as a result.
  - The new stream is identical across card subsets (gpu0+gpu2, gpu1+gpu2, gpu0+gpu1), repeated runs, and with
    every allocation poisoned (zero, one, NaN + finite check).
  - So the GPU path is deterministic and reads no uninitialised memory.
- **The files are intact.** Both parts hash-match Hugging Face's published SHA-256, and a full rescan finds 0
  non-finite scales.

Interpretation:
- **The page-cache copy was corrupted.** The model (62 GB) exceeds free RAM, so that page was eventually evicted and
  re-read cleanly from disk.
- **Non-ECC RAM:** the host's DIMMs report `Error Correction Type: None`.
- **No logged errors:** no MCE, EDAC or storage errors were logged.
- **Cause not determined.** Candidates: a RAM fault, a misdirected DMA write into a page-cache page (GPU or other
  device), or a transient storage read error.
- **Only one corruption was visible.** It was the only one producing a NaN; others would be silent.

Read-only recommendations (owner decisions):
- **Memory test:** run memtest86+ (offline) on the 64 GB.
- **Hash on load:** hash-verify model parts before each gate campaign (`sha256sum` against the Hugging Face `lfs.oid`).
- **Page-cache spot check:** after GPU windows, re-hash a cached part, i.e. a page-cache read
  (`vmtouch` + `sha256sum`). A mismatch with the file on disk means in-memory corruption.
- **Re-record references** (suite outputs, golden tokens) only from hash-verified loads.

## 3. Per-stage decode anatomy: UD-Q8_K_XL, 3 cards, plain M=1, tg256 (`VJ_Q4_TIMELINE=1`)

How the table was measured:
- **Stamps:** `vj_q4x_stamp` writes `s_memrealtime` after every dispatch. Each row's time is kernel plus its launch
  gap, plus about 1 µs for the stamp itself.
- **Bytes:** weight bytes only (q8 = cols + cols/16 bytes per row; F32 = 4 B per element). Activation reads are not
  counted.
- **Wall time:** the same prompt and binary without stamps.

Decode passes: 255. Wall without timeline: 56.8 tok/s = 17.61 ms/tok. Timeline GPU sum: 17.20 ms/tok (includes ~1 us stamp per dispatch). Roofline used: 980 GB/s.

| Stage | Dispatches/tok | GPU ms/tok | % of GPU sum | Weight MB/tok | Achieved GB/s | % of roofline | ms/tok at roofline |
|---|---:|---:|---:|---:|---:|---:|---:|
| moe_router_gu | 320 | 4.420 | 25.7 % | 886.4 | 201 | 20 % | 0.904 |
| hc_mix_ffn | 280 | 2.107 | 12.3 % | 179.7 | 85 | 9 % | 0.183 |
| hc_mix_attn | 277 | 2.062 | 12.0 % | 179.7 | 87 | 9 % | 0.183 |
| gdn_in_proj | 90 | 1.434 | 8.3 % | 806.3 | 562 | 57 % | 0.823 |
| moe_down | 120 | 1.186 | 6.9 % | 356.5 | 300 | 31 % | 0.364 |
| gdn_conv_rec | 60 | 1.016 | 5.9 % | 0.0 | 0 | 0 % | 0.000 |
| gdn_out_proj | 60 | 0.982 | 5.7 % | 267.4 | 272 | 28 % | 0.273 |
| lm_head | 2 | 0.570 | 3.3 % | 540.3 | 947 | 97 % | 0.551 |
| shexp_down | 80 | 0.526 | 3.1 % | 44.6 | 85 | 9 % | 0.045 |
| hc_combine | 80 | 0.491 | 2.9 % | 0.0 | 0 | 0 % | 0.000 |
| attn_qkv | 40 | 0.486 | 2.8 % | 200.5 | 413 | 42 % | 0.205 |
| argmax | 1 | 0.385 | 2.2 % | 0.0 | 0 | 0 % | 0.000 |
| attn_core | 20 | 0.377 | 2.2 % | 0.0 | 0 | 0 % | 0.000 |
| ple_engram | 5 | 0.340 | 2.0 % | 22.3 | 66 | 7 % | 0.023 |
| moe_combine | 40 | 0.295 | 1.7 % | 0.0 | 0 | 0 % | 0.000 |
| attn_out_proj | 20 | 0.265 | 1.5 % | 89.1 | 337 | 34 % | 0.091 |
| moe_act | 40 | 0.207 | 1.2 % | 0.0 | 0 | 0 % | 0.000 |
| out_hc_mix | 7 | 0.054 | 0.3 % | 4.5 | 83 | 8 % | 0.005 |
| **total** | 1542 | 17.202 | 100 % | 3577.2 | 208 | 21 % | 3.650 |

Activation quantization (vj_q4x_quant_q8, inside the stages above): 365 dispatches/tok, 2.068 ms/tok.
Wall minus GPU sum (host hops, batch-submit latency, stamp overhead not attributed): +0.41 ms/tok (negative = timeline overhead exceeds host time).


### UD-Q4_K_XL, N=1 on gpu2
- **Plain tg256 without timeline: 55.0 tok/s.**
- **The timeline for this run is not usable.** A single card runs the whole pass as one batch. With a stamp after
  every dispatch it exceeds the runtime's **2,048 kernarg slots per batch** (`rank 0 exhausted 2048 kernarg slots`).
  The timeline now drains every 900 stamps, but that perturbs N=1 timing (the stage sums disagree with wall time).
- **Use this instead:** UD-Q8_K_XL stage shares; the per-dispatch costs are the same kernels.
- **N=1 itself fits:** without the timeline a pass is ~1,540 dispatches, under the limit. But **any** path that adds
  dispatches per batch on one card (MTP K≥3 verify on N=1, longer fused chains) must stay under 2,048 or submit
  mid-pass.

### Float-activation reference path (`--no-dp4a`, Option 1 exact reference)
- **27.2 tok/s with timeline.**
- **Same structure, wider weights:** 5.07 GB/token (BF16 dense tensors kept as shipped), 1,177 dispatches/token.
- **Its large gaps:** `moe_down` at 81 GB/s, LM head on the FP GEMV at 195 GB/s, `moe_router_gu` 8.15 ms.

## 4. Hot-kernel ISA (`llvm-objdump-18`, `llvm-readobj --notes`)

| Kernel | VGPR | SGPR | LDS B | private B | .text B | dwordx4 loads | max loads before vmcnt wait | glc/slc |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| vj_q4x_gemv_q8 | 30 | 48 | 0 | 0 | 5,636 | 20 | 5 | none |
| vj_q4x_gemv (FP/F32 path) | 40 | 36 | 0 | 0 | 13,060 | 88 | 5 | none |
| vj_q4x_gdn_step | 59 | 50 | 1,032 | 0 | 4,356 | 0 | 8 | none |
| vj_q4x_moe_router | 20 | 22 | 1,076 | 0 | 2,564 | 0 | **1** | none |
| vj_q4x_argmax | 8 | 16 | 32 | 0 | 1,284 | 0 | **1** | none |
| vj_q4x_quant_q8 | 9 | 20 | 0 | 0 | 772 | 0 | 1 | none |
| vj_q4x_rms_groups | 13 | 24 | 16 | 0 | 1,284 | 0 | 1 | none |

- **Gates:** all kernels have 0 B private segment, none uses `buffer_load ... lds`, and every `.text` is under
  24,576 B.
- **Grid fill vs 240 WG slots (60 CUs × 4):**

| Kernel | WGs | Fill |
|---|---|---|
| gdn_step | **32** (one 128-thread WG per head) | under-filled |
| HC `down_inject` GEMV | **65** (260 rows / 4 rows per WG) | under-filled |
| F32 router GEMV | **64** (256 rows) | under-filled |
| shared-expert gate scalar (`shg`) | **1** | under-filled |
| moe_router (top-8) | **1 per token** | under-filled |
| argmax | **1** | under-filled |
| everything else | ≥ 240 | full |

## 5. Top inefficiencies, ranked by recoverable ms/token

Recoverable = stage GPU ms minus the same bytes at 980 GB/s; a stage with no weight bytes counts in full. These are
upper bounds; fusing kernels removes both their launch gap and their extra activation traffic.

| # | Inefficiency | Now ms/tok | Floor ms/tok | Recoverable | Fix |
|---|---|---:|---:|---:|---|
| 1 | **HC mixer chain** (attn + ffn + out): 7 dispatches per mixer, 564/tok, 85 GB/s; the 260-row `down_inject` GEMV fills only 65 WGs | 4.22 | 0.37 | **≈3.8** | Fuse rms + activation quant into one kernel; split-K (×4) for the 260-row GEMV with `scale_silu` + quant in its epilogue; fold `hc_mix_out` into the `up` GEMV epilogue. 7 → 3 dispatches per mixer, all grids ≥ 240 WG |
| 2 | **MoE router + gate/up block**: 320 dispatches/tok; F32 router GEMV on 64 WGs (17.7 µs), `shg` on 1 WG (17.7 µs), single-WG top-8 (17.6 µs), separate quant | 4.42 | 0.90 | **≈3.5** | Router logits + `shg` + shared gate/up in one fused launch (F32 router kept exact as an F32 segment); wave-parallel top-8; routed gate+up in one ids launch (already in `vj_gemv_q8_fused`, which needs a producer-side quant to beat the separate path) |
| 3 | **Activation-quant tax + mid-size GEMV fixed cost**: 365 quant dispatches/tok (2.07 ms, inside the stages above); `moe_down`, `gdn_out_proj`, `attn_out_proj` and `shexp_down` at 85–340 GB/s | 2.96 | 0.77 | **≈2.2** | Emit q8 activations from the producers (swiglu, gdn_step, attention, combine epilogues) so the GEMV reads ready int8; 2-row-per-wave layout for K = 512 rows (moe_down: 1 load per lane today) keeping the per-row summation order |
| 4 | **GDN recurrence**: `gdn_step` on 32 WGs (27.6 µs), plus a separate conv dispatch | 1.02 | — | **≈0.7** | Split each head's state rows across 4–8 WGs (Split-V, 128–256 WG), fold `gdn_conv` into the step prologue |
| 5 | **Element-wise tail** (`hc_combine`, `moe_combine`, `moe_act`) plus **argmax** (one WG over 248,320 logits, 385 µs) | 1.38 | — | **≈1.2** | Fold combine/act into the neighbouring GEMV epilogues; two-stage argmax (240 WG partial maxima + 1 tiny reduce, ~20 µs) |

- **Total addressable:** ≈11 of the 13.5 ms/tok non-bandwidth time.
- **Not ranked: platform clock behaviour** (§2), whose cost is unmeasured and needs the owner-approved DPM A/B.
- **Not recoverable:** the 0.41 ms/tok host share.

## 6. Order of work that follows from the data

1. **Dispatch collapse on one card first** (items 1, 2, 5, then 4 and 3). Gate:
   - MTP output identical to plain on every suite prompt;
   - statistical gate vs the float reference (flips only at reference near-ties, KLD logged);
   - 0 B spill, VGPR ≤ 48 / ≤ 64, `.text` < 24,576 B, RAS 0/0/0.
2. **TP=3 over PEER_BAR_P2P (12.1 µs/AR).** Worth it once the per-token dispatch chain is a few ms. Its gain is
   bandwidth (3 × ~980 GB/s) and keeping every card busy, which also removes the idle-card deep-sleep case.
3. **Persistent 240-WG super-kernels** for the remaining per-layer chain.
4. **Keep the 2,048-kernarg-slot batch limit in mind** for N=1 paths with more than ~2,000 dispatches per pass.

## 7. Reproduce

```
vj_qwen4exp_gpu none --hbm-probe --hsaco <hsaco dir>                       # HBM2 probe, all visible GPUs
VJ_Q4_TIMELINE=1 vj_qwen4exp_gpu <model.GGUF> --hsaco <dir> --tokens <ids> --n 256   # per-stage table
VJ_GPU_DEVICES=2 ...                                                       # N=1 on one card
vegajet bench --bench-ar --hsaco-dir <dir> --gpu 0,1,2                     # AllReduce RTT
```
