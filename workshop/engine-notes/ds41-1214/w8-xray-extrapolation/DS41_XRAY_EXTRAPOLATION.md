# DS41-1214 X-Ray Extrapolation: measured 3x MI50 lessons applied to Recipe B, before first silicon

Date 2026-12-14. Worker w8. **Offline and read-only.** No `/dev/kfd`, `gpuq`, `rocm-smi`, GPU build or live-tree edit.
Everything I wrote is in `$WORK` = `/srv/dev-bulk/builds/vj-ds41-1214/w8-xray-extrapolation/`:
`DS41_XRAY_EXTRAPOLATION.md` (this file), `PREEMPTIVE_OPT_CHECKLIST.md`, `model/ds41_model.py` (the whole calibrated
model; `python3 -I model/ds41_model.py` reproduces every DS41 number below), `model/lanes.py` (lane-utilisation table),
`model/ds41_model_out.json`.

**Nothing in the DS41 sections has run on a GPU.** Every DS41 figure is a model output with a stated anchor. Every ancestor
figure is cited with its file and is labelled *measured* only if a real run log, X-Ray capture or probe backs it.

---

## 0. Read this first: headline, and what the data does not support

### 0.1 Headline (Recipe B, 3x MI50, 200 W cap, 1140 MHz HBM2, TP=3)

| mode | pessimistic **P** | expected **E** | optimistic **O** | HBM2 floor (same bytes) |
|---|---:|---:|---:|---:|
| bytes read per GPU per token | 4,623 MB | 3,289 MB | 2,908 MB | |
| raw `M=1` decode | 27.1 ms = **36.9 tok/s** | 16.06 ms = **62.2 tok/s** | 10.4 ms = **95.9 tok/s** | 4.60 ms (E bytes @ 715 GB/s) = 217 tok/s |
| `M=6` DSpark, step wall | 49.8 ms | 28.9 ms | 18.8 ms | |
| `M=6` tok/s at tau 2.5 / 3.0 / 3.5 / 4.0 | 50 / 60 / 70 / 80 | **86 / 104 / 121 / 138** | 133 / 159 / 186 / 212 | |
| break-even tau vs raw `M=1` | 1.84 | **1.80** | 1.81 | |

* **P** = the bytes the w2 pack produces *today* (trunk copied verbatim as FP8, `wo_a` bf16) and Hy4-day-1 kernel quality.
* **E** = mixed-precision trunk (see section 3.1) and kernels at the level Hy4 reached after about 25 measured passes.
* **O** = everything W4A4, Qwen-class tuned kernels. Treat as a ceiling, not a plan.
* E reaches 205 GB/s whole-token effective, 24% of the 841.6 GB/s warm calibration. That is the same band Hy4 reached
  (section 1.7: 12.35 ms for 2.2 to 2.4 GB, 180 to 200 GB/s). The floor-to-wall gap is a latency problem, not a bandwidth problem.

### 0.2 Corrections to inputs I was given (please read before trusting any ratio)

1. **Recipe B is 74.71 GiB, not 68.12 GiB.** `w2-pack-prep/PREP_REPORT.md` section 6 deliberately packs at group 64
   (one 32-bit metadata word per 64 weights, `vj_vm_desc.hpp:172`), i.e. 2.50 / 3.50 bpw = 80.22 GB. `DS41-1214-MEMORY.md`
   quotes the group-256 nominal (2.25 / 3.25 bpw = 68.12 GiB). My model reproduces both (74.707 vs 68.115 GiB). All per-token
   byte numbers below use group 64, the layout the device reads.
2. **`~1.71 GB/GPU/token` (MEMORY.md) cannot be reproduced.** From `config.json` and `inference/model.py` the routed experts alone
   are 1.003 GB/GPU/token (group 64), and the cheapest sane trunk adds 1.9 GB. I get 2.9 GB (all W4A4) to 4.6 GB (verbatim FP8).
   The "2.0 to 2.4 ms physics floor" becomes 4.1 to 6.5 ms at the 715 GB/s span-calibrated rate.
3. **The packed trunk is verbatim FP8 today** (`PREP_REPORT.md` s6: "copied verbatim (1 byte/weight + its scale grid)"). The W4A4 trunk
   in MEMORY.md is a conversion nobody has built. That is the single largest lever (checklist item 1).
4. **`attn.wo_a` is declared `dtype=torch.bfloat16`** (`model.py:646-650`): 67 MB/layer, 2.7 GB in total, 25.2 MB/layer on the heaviest rank.
5. **HBM headroom.** 74.71 GiB bank plus 12.5 to 14.0 GiB trunk/DSpark = 87.2 to 88.7 GiB of the 91.5 GiB usable. That leaves only
   2.8 to 4.3 GiB for KV, scratch and BAR0 buffers, not the 9.4 to 10.9 GiB MEMORY.md quotes.
6. **`rig-results/*.jsonl` carry no performance data.** All 24 lines are `gpuq` smoke/permission/inventory runs (`label` in
   `gpuq-count`, `gpuq-cpu-smoke`, `gpuq-inventory`, `gpuq-permissions`, `rc=0`, `seconds=0`). Real throughput logs live in
   `genesis-exp/runs/*.log` (101 files) and `$HOME/vj_xray_reports/`. I used those.
7. **The X-Ray Runs 1 to 4 (`ALL_XRAY_RUNS.md`, `run4_v3_deep.md`) are Qwen4-35B-A3B-UD-Q4_K_XL, not Hy4.** `FIVE_DECODE_PATCHES_AND_THROUGHPUT.md`
   and `SCORECARD_TP3.md` identify the model (GDN+GQA hybrid, 256 experts, top-8, `M=2` verify, 40 layers). Hy4's own
   X-Ray captures are `genesis-exp/runs/xray-pass*/xray_raw.jsonl`; I aggregated them myself (section 1.7).
8. **Status of sibling workers.** `w4-mla-kvshare` has no `REPORT.md`: `vibe.log` is a string of API 500 errors; it left a delta patch,
   a compiled `.o` and a probe. `w6-dspark-m6` has `AUDIT.md` only (compile-only, 0 scratch/spills on all 13 kernels, never executed). `w7` has a `REPORT.md` I did not need.
9. **Source/binary skew affects the "already in `$EXP/src`" claims** (`ds-audit-optimizations-status/AUDIT_REPORT.md` s5.1). The Hy4 straight kernels
   (`vj_hy4_mla_straight`, `vj_hy4_straight`, `vj_hy4_post_straight`, `vj_hy4_mla_batch`, `vj_hy4_ffn_batch`) are **binary-only in `$EXP/hsaco`**.
   The sources exist only as staging dirs under `genesis-v2/`. `vj-models-prep/ops/kernels` contains no `vj_hy4_*` file at all.
10. **The `Mixer::Gqa` MTP hardcode is fixed in `$EXP/src` but not in `vj-models-prep`.** `$EXP/src/core/vm_engine.cpp:5494` now calls
    `blueprint::mtp_mixer_for(...)`; `vj-models-prep/core/vm_engine.cpp:3976` still reads `dm_desc.mixer = {blueprint::Mixer::Gqa};`.
    MEMORY.md's "carries straight over from `$EXP/src`" is true for the file in `$EXP/src`, false for the tree DS41 is being built in.
11. **Large-M Prefill Suite**: MEMORY.md lists it as carrying over. The audit (s5.2) shows it does not apply (14/15 hunks) and, if forced,
    re-implements `VJ_BAR0_AR_BATCH` with `row_stride = rows1`, which breaks the uniform-pitch invariant. Do not apply verbatim.

### 0.3 Evidence grades used below

* **[M]** measured on silicon: a run log, an X-Ray capture or a probe.
* **[M-A/B]** measured as an alternating warm A/B inside one process (strongest).
* **[C]** CPU-proven or compile-proven (gates, ISA, emulator). Not a speed.
* **[D]** derived from a config or an arithmetic identity.
* **[E]** modelled estimate.

---

## 1. Measured silicon lessons from the ancestors

### 1.1 Which model measured what

| ancestor | what the archives actually contain | quality of evidence |
|---|---|---|
| **Hy4-Flash-AD-IQ2** (42 layers, hidden 3072, MLA latent 512+64, 512 experts top-16, IQ2/Q3, TP=3) | 101 run logs (`runs/pass*.log`, 12.35 ms best), 5 `xray-pass*/xray_raw.jsonl` per-op captures, warm A/B logs (`pass25b/27a/27b/27c`), M=6 fast-batch verify (52.6 ms), DFly2 drafter | **richest**: real M=1, M=6, drafter |
| **Qwen4-35B-A3B-UD-Q4_K_XL** (40 layers, GDN+GQA, 256 experts top-8, hc, TP=3) | X-Ray Runs 1 to 4 (`M=2` verify, 163.8 tok/s), `SCORECARD_TP3.md` raw `M=1` 99.6 to 104.1 tok/s, `EXPERIMENT_LOG.md` | richest **per-phase / barrier / BAR0 / host** data |
| **Ornith** | `vj_ornith_*` kernels and the "frozen Ornith runner" in the audit. **No separate Ornith timing exists in the archives**; the X-Ray audit says its repo checkout is not the Ornith runner | none beyond code-size inventory (`docs/kb/THEORY.md`) |
| **Flint Q8_0** (49 layers, 99 dispatches/token) | `runs/flint-q8-baseline.log`: **15.34 ms = 65.2 tok/s [M]** (45.38 GiB). `SCORECARD_TP3.md`: 73.1 tok/s, 13.69 ms at 150 W, "~100% rank-1 HBM2 saturation" (claimed, not re-derivable). `flint-q4-baseline.log` ends in `verify_batch kernel status 1`: **no number** | one dense number |
| **Ling-3.2-Air** | `ling32-tp3-oneshot-live.log`: 19.04 ms and 28 to 29 ms/token with **`tokens != run 0` on 2 of 3 runs** (non-deterministic output, 235 dispatches/token, 70.48 GiB): **invalid as a speed**. `ling-3.2-air-bringup-tp3.log`: `no blueprint for architecture 'bailingmoe3'`. Kernels are staged and CPU-gated only | bandwidth arithmetic and kernel design lessons only |

### 1.2 HBM2 GB/s by format and path

| path | GB/s | grade | source |
|---|---:|---|---|
| peak pure HBM2 stream, 480 WG, one card | 955.38 | M | `docs/kb/THEORY.md` |
| warm HBM2 read, TP=3, 200 W, 1140 MHz | 841.6 / 841.2 / 840.5 | M | `THEORY.md` / `RIG_POLICY.md` |
| **25 GiB span (TLB pressure)** | 816 / **715** / 819 | M | `THEORY.md`. DS41 holds 27 to 30 GiB per card, so use 715 |
| Q8 dp4a live streaming rate | 865.3 | M | opus-d "live PW-25 rates" (`opus-d-300tok-arch/SUMMARY.md` s2) |
| Q4 (`VJ_Q4_DOT8`) live streaming rate | 678.2 | M | same |
| LM-head GEMV, Qwen `M=2` | 624 (74% of floor) | M | `run4_v3_deep.md` s4 (`head.lm_gemv`) |
| Hy4 routed MoE, IQ2_XXS/IQ2_S LUT kernel | **151** | M | `opus-z .../SUMMARY.md` (10.52 MB per launch) |
| Qwen routed MoE `p23_topk_gu`, `M=2` | 93 (rank 2: 112 model) | M | `run4_v3_deep.md` s4 |
| Qwen dense GDN QKVZ | 140 | M | same |
| **whole token, Hy4 pass11 (23.04 ms, 2,987 MB)** | 130 (15% of floor) | M | `opus-d` s1.2 |
| **whole token, Qwen `M=2` verify (10.94 ms, 958 MB)** | 87.6 (10.4%) | M | `run4_v3_deep.md` s1 |
| whole token, Hy4 final (12.35 ms, 2.18 to 2.44 GB from `byte_budget`) | 177 to 198 | M and D | `pass29d` + `opus-d` byte table |

Little's law (`opus-z`, `opus-o`): 0.5 MB in flight and about 2 us loaded latency cap a phase at about 250 GB/s. Bytes are not the first limiter on this
rig; **bytes in flight and dependent round trips are**. That is why the LUT-free dot8 formats help twice: fewer ALU cycles per byte and a simpler load schedule.

### 1.3 BAR0 AllReduce, AQL launch and host submit

| quantity | value | grade | source |
|---|---|---|---|
| BAR0 peer AR, FP16, 6 KiB, TP=3, isolated probe | **12.09 us best, 12.12 us mean** (64 rounds, 0 errors) | M | `THEORY.md` |
| Hy4 in-kernel `ArTile` bucket, `M=1` | 0.647 ms / 84 AR = **7.7 us each** (range 7.1 to 8.2) | M | `xray-pass25b`, `ds-m6-verify-superopt` s0 |
| Hy4 fitted AR model | **2.5 us + wire_bytes / 8.7 GB/s**, 84 AR/token, 1.85 MB/rank/token | M (fit) | `ds-m6-verify-superopt` s0 |
| Hy4 exchange incl. waits | 18.97 us per exchange | M | `opus-p .../SUMMARY.md` (wave 10 `p5_comm_algebra`) |
| Qwen `M=2`: phases `*.ar_hcpost` | 1.41 ms / 80 AR = **17.6 us each** incl. `hc_post`; pure peer-flag wait 0.58 ms = 7.3 us | M | `run4_v3_deep.md` s1, s4 |
| `M=6` AR (Hy4 model) | 2.88 ms for 84 AR = 34 us each; serial would be 3.93 ms | E | `ds-m6-verify-superopt` s5 |
| AQL inter-kernel gap, Hy4 | 0.80 ms / 170 boundaries = **4.7 us per boundary** | M | `opus-d` s1.3 |
| AQL gaps, Qwen | 78 gaps = 0.26 ms = 3.3 us each | M | `run4_v3_deep.md` |
| Hy4 launches/token, gaps outside VM programs | 171 launches, `outside_program_ms = 3.94` (23 us per launch incl. the MoE kernel itself) | M | `opus-u` |
| host before / after GPU, Hy4 `M=1` | pre 0.173 ms, post 0.021 ms | M | `xray-pass25b` `m1` records |
| host, Qwen `M=2` | emb 0.14, upload 0.14, download 0.05, other 0.24, MTP 0.60 ms | M | `run4_v3_deep.md` s1 |
| single doorbell per token | already live (171 packets, 1 BARRIER_AND, 1 doorbell) | C | `opus-d` s1.3 |
| `VJ_VRAM_KERNARG` (Opus W) | **no gain**: pass24 13.80 ms vs pass22b 13.70 ms | M | `runs/pass24`, `pass22b` |
| rank-parallel two-phase submit (Opus U) | **no gain**: 13.73 vs 13.74 ms; CPU saving 18 to 20 us/token | M and C | `runs/pass22a/22b`, `opus-u` |
| C2 barrier-free AQL chain (Opus R) | **unmeasured**; bound 78 of 170 boundaries x about 3 us = 0.2 to 0.3 ms | E | `opus-r` s0 |

**Lesson:** AQL and host submit are worth about 0.75 ms plus 0.2 ms per token (about 6% on Hy4). Both cheap submit patches measured as zero. Do not spend Phase-3 time on them.

### 1.4 MLA absorb, mHC, FFN pre/post

| change (Hy4 unless stated) | A/B ms/token | delta | grade | source |
|---|---|---|---|---|
| **Opus Y**: MLA `absorb()` one pass, 13 loads in flight, 1 dependent round trip | 13.36 -> 12.55 / 12.54 (3 alternating pairs) | **-0.81 ms (-6.0%), -19 us/layer** | **M-A/B** | `pass27b-warmab-base-vs-opusy.log` |
| Opus Z: L2 prefetch + handoff without drain in `moe_iq_16_22` | 13.36 -> 14.27 | **+0.91 ms (regression)** | M-A/B | `pass27a` |
| Opus AA: FFN pre/post barrier cut **plus** weight prefetch (VGPR 61 -> 64) | ybase 12.65/12.55 vs pre 13.46, post 12.93, both 13.19-13.63, no-prefetch 13.07 | **+0.3 to +0.9 ms: every arm regressed** | M-A/B | `pass27c` |
| Opus X vs V quad-merged MoE | 13.62 vs 13.57 | -0.05 (noise) | M-A/B | `pass25b` |
| Opus V compact MoE | 14.28 -> 13.74 | -0.54 | M | `pass21b -> 22a` |
| Opus I MLA sub-8 ms + q_a W4 | 15.65 -> 15.01 | -0.64 | M | `pass14a -> 14b` |
| Opus M barrier cut (MLA, 96-producer/12-consumer flag barrier) | 14.92 -> 14.77 | -0.15 | M | `pass16 -> 17` |
| Opus N FFN barrier cut | 14.77 -> 14.76 | 0 | M | `pass17 -> 18` |
| Norm/HC/Q bucket, norm+gemv fusion (Codex G/H) | 5.963 -> 2.330 ms | **-3.63 ms (-86 us/layer)** | M (op buckets, bundled with W4) | `xray-pass11` -> `xray-pass13-buckets` |
| `GemvQ8` bucket in the same pair | 3.785 -> 1.277 ms | -2.51 ms | M (bundled) | same |
| router `RouterTopK` bucket fused away | 0.857 -> 0 ms | -0.86 ms (20 us/layer) | M | `xray-pass11` -> `pass15-buckets` |
| BF16 vs F32 router kernel | 0.580 vs 0.996 ms | -0.42 ms | M (kernel bench) | `opus-d` finding 5 |
| 3-bit gate | `pass22b 13.73 -> pass23 13.66` | -0.07 | M | |
| 3-bit all | 13.63 -> 13.38 | -0.25 | M | `pass25b -> 26b` |
| Qwen `fused_hc` silently disabled on 79 verify ARs (`tile_rows` clamp 2048 vs 256) | | **-0.37 ms/step when fixed** | M | `EXPERIMENT_LOG.md` 2026-12-08 |
| Qwen PLE bytecode fallback in `verify_batch` | | -0.25 ms/step | M | same |

Hy4 whole-token buckets at 73 tok/s (`xray-pass25b-73toks`, median of 14 steps, wall 13.64 ms, GPU 13.38 ms, 171 launches): GridBar 1.456, GemvQ8 0.920, GemvQ4 2.046,
ActMul 2.019, ArTile 0.647, **Norm/HC/Q 2.069 (49 us/layer)**, Other 0.276, plus 3.94 ms outside-program (MoE kernel 3.1 + gaps 0.8).
Serialized per-dispatch medians, 42 layers: MLA 155.0 us, FFN-pre 77.8, `moe_iq` 86.4, FFN-post 50.0 (sum 369 us, which exceeds the real 325 us/layer wall because serialization adds about 11 us per launch).

**Lessons**: (a) fusing norm and mHC into the projection kernels was worth 3.6 ms, 28% of the final token time. (b) Adding VGPRs for prefetch regressed two kernels. Gains come from
removing dependent round trips, not from adding loads. (c) Barrier cuts are worth tenths of a millisecond, not milliseconds. (d) Qwen's X-Ray audit found **1.47 ms of barrier wait,
and 52.9% workgroup imbalance at `moe.p1_rtr_sh`** (router+shared share one barrier with unequal producers).

### 1.5 `M=6` verify: speed and the slot-1 bug family

Measured Hy4 fast-batch verify (M=6, `VJ_HY4_FAST_BATCH=1`, DFly2 drafter), `spec_prof`:

| run | verify ms/step | draft ms/step | mean_accept | tok/step | tok/s decode | source |
|---|---:|---:|---:|---:|---:|---|
| pass31d, exact-verify hybrid | 183 to 193 ms/token | | 0.48 | 1.48 | 5.2 | `pass31d` |
| pass32c, after rope split-half fix (AE) | 81.2 -> 54.8 over 3 runs | 13.5 | 0.82 | 1.82 | 14.5 -> 27.3 | `pass32c` |
| pass33b, after slot-1 fix (AH) | 64.62 | | 1.03 / 0.91 | 2.03 / 1.91 | 26.2 | `pass33b`, `ds-fast-batch-to-20ms` s0 |
| **pass34a**, dedup + 78 HC half-merges ("fast20ms") | **52.60** (2,735 ms / 52 steps) | 13.55 (704.56 ms / 52) | 0.83 | 1.83 | **27.7** (36.06 ms/token) | `pass34a` |

* **52.60 ms is 4.26x the measured `M=1` token (12.35 ms)**, and 33 to 36 ms above the structural model (18.96 ms; `ds-m6-verify-superopt` s5). The gap is **unattributed** (audit s6).
  `VJ_BAR0_AR_BATCH` is wired and gated but has never run on silicon.
* The audit's own headline is that this path is a net loss on Hy4: 27.7 tok/s vs 80 tok/s raw.
* Qwen `M=2` after the straight-line verify kernels: 10.9 to 11.15 ms vs 9.6 to 10.0 ms `M=1` = **1.09 to 1.16x** (not the 2.4x of the early pass, `SCORECARD_TP3.md`). 163.8 to 167 tok/s vs 99.6 to 104.1 raw.
  `MTP_K=2` (`M=3`) was **ruled out** on Qwen: +30% wall for +20% tok/step.
* The model for `M=6` (`ds-m6-verify-superopt` s5) says verify stays under 16 ms **iff the 96 selections dedup to about 40 unique experts or fewer**; independent routing over 512 experts gives
  U = 88.6 and 19 ms. Qwen measured the correlation directly: **U = 12.62 vs 15.75 independent (factor 0.80)** at `M=2`, and a Pearson 0.91 to 0.97 between U and `p23_topk_gu` time.

**The slot-1 doubling bug (Opus AH) and its relatives** (all root-caused offline, fixes confirmed by the later acceptance rise on silicon):

| bug | mechanism | measured effect |
|---|---|---|
| `value_gate` token stride via `Input(addr)` | `Input()` builds a descriptor with `readfirstlane` on the address; `m = t >> 5` is **not wave-uniform**, so odd tokens read token m-1's gate. Prefill wrote corrupt KV for odd positions | acceptance capped at 1 per step; `1265 1265`, `2122 2122` doubled tokens. Fixed: 0.91 -> 1.03 |
| per-token stride taken from the wrong VA map (`Ctx::vbytes`, first-fit allocator reuses VAs) | garbled non-deterministic attention, 0/41 MoE matched | `ds-fix-fast-batch-bug`, Opus AD |
| paired `lm,sd` ArTile did not reduce `sd` in batch layout, plus per-AR bank pitch | wrong `259` prefill token, doubled verify tokens | Opus AF |
| drafter read the target's rope cache split-half as adjacent-pair | 0.48 mean_accept | -> 0.82 after the Opus AE remap |
| Qwen `V2` verify dispatches lacked `bd.barrier = true`; `E1` missing `__syncthreads()` after `sm_ell[m]` writes | `K=1` acceptance 0.08 | **0.08 -> 0.55** |
| Qwen `T2b` `rx_b` sized for `M=1` (`2*tp*d_model*4`) | `M>1` P2P RX overrun | capped `batch_M`, fail-closed bounds |
| Qwen `T1` BAR0 flag aliasing: adjacent tiles in one 64-B PCIe line | AR corruption | `[peer][tile & 63u]*16u`, **`ar_tiles <= 64`** |

### 1.6 Draft latency

| drafter | cost | grade | source |
|---|---|---|---|
| Hy4 DFly2-B6, external, 3 layers, 3.94 GiB, **rank 0 only**, B=5 | **13.55 ms/step** = 2.77 ms x 4.9 calls = **1.1x a full `M=1` token** | M | `pass34a` `spec_prof` (704.56 ms / 52 steps) |
| Qwen built-in `blk.40` MTP, `M=2` | 0.49 to 0.60 ms | M | `run4_v3_deep.md`, `EXPERIMENT_LOG.md` |
| Hy4 generic `nextn` | 2.77 ms/call | M | `pass34a` |
| Ling `blk.42` nextn (projected) | 0.24 ms (0.11 with 32K shortlist) | E | `MI50-LARGE-MODEL-RUNBOOK.md` |
| DFly2 modelled draft | 0.484 ms trunk + 0.468 ms/slot at 50% of 2.52 TB/s | E | `ds-mtp-verify-pipeline/sim_report_causal.md` |

Acceptance, as **tau = tokens committed per verify step = 1 + mean_accept**:

* **Live silicon, Hy4+DFly2:** 1.63 (reasoning-mode chat/code) to 2.10 (`pass32d`); 1.83 at `pass34a`. All measured values are **below your 2.5 to 4.0 range**.
* **CPU reference on real captured Hy4 traces:** tau 4.403 (no-think, `block=causal`, 273 blocks, `sim_report_causal.md`, validated against `accept_final.log`). The staged `vj_dfly2_fast` emulator records 4.083 (12 blocks) and 3.688 (16 blocks) and contradicts itself (audit s5.6). In reasoning mode the same reference gives **tau 2.55 greedy-continuation / 1.03 mean_accept on the live schedule** (`opus-ag`).
* **Conclusion:** tau = 2.5 to 3.0 is a no-think / copy-heavy outcome; reasoning-heavy traffic lands at 1.6 to 2.1. I report tau 1.9 as a fifth column below so the downside is visible.

### 1.7 Hy4 measured pass-by-pass progression (raw `M=1`, 3-card, steady-state rank-1/2 `ms/token`, 48 generated)

| pass | change | ms/token | tok/s |
|---|---|---:|---:|
| 2 | exact, generic path | 30.2 | 33.1 |
| 9 | `vj_hy4_straight` | 26.7 | 37.4 |
| 11 | 100% straight (gate+out W4) | **23.09** | 43.3 |
| 11x | `extreme` (82 launches silently fell back) | 25.84 | 38.7 |
| 12 | balanced + BF16 | 16.35 | 61.2 |
| 13 | extreme true BF16 | 15.77 | 63.5 |
| 15 | Opus J FFN overlap | 15.00 | 66.6 |
| 19 | Opus L host-pre + engram W4 | 14.63 | 68.3 |
| 21b | extreme2c + kv W4 | 14.28 | 70.0 |
| 22a | Opus V compact MoE | 13.74 | 72.8 |
| 25b | Opus X | 13.62 | 73.4 |
| 26b | 3-bit all | 13.38 | 74.8 |
| 27b | Opus Y MLA absorb | 12.55 | 79.7 |
| **29d** | DS-3 + DS-1 (IQ2-ALU) | **12.35** | **81.0** |
| Flint Q8 | dense | 15.34 | 65.2 |

---

## 2. DS41-1214 geometry (from `config.json` and `inference/model.py`)

40 layers, all MoE, hidden 5120, 64 heads x head_dim 512 (one shared KV head, `qk_rope_head_dim` 64), `q_lora` 1280, `o_lora` 1024 x `o_groups` 8, window 128, indexer 32 x 128 `topk` 512 on 8 layers,
KV sources `[2, 8, 14, 20]`, 4-stream Sinkhorn mHC (20 iterations), Engram on layers `[1, 14]`, DSpark 3 layers x 128 experts top-3, block 5, markov rank 256.

| fact | value | consequence |
|---|---|---|
| `d_ff / TP` | 2304 / 3 = **768** | `w1/w3`: 768 rows x K = 5120. `w2`: 5120 rows x **K = 768** |
| experts kept | 160 of 384 | router `[160, 5120]` fp32 = 3.28 MB/layer, replicated |
| expert bytes per GPU (g64) | 4.178 MB (`w1` 1.229, `w3` 1.229, `w2` 1.720) | 6 per token = **25.07 MB/layer = 1,003 MB/token** |
| heads over TP | 64 / 3 = 22 / 21 / 21 | rank 0 reads 4.7% more `wq_b` |
| `o_groups` over TP | 8 / 3 = **3 / 3 / 2** | `wo_a`/`wo_b` K = 3072 / 3072 / 2048: rank 2 idles about 33% of the `wo_b` phase unless rebalanced |
| `q_lora` 1280 | not divisible by 3 (426.67) | keep `wq_a` replicated; shard `wq_b` by heads |
| vocab 129280 / 3 | **43094 / 43093 / 43093** | 43094 mod 64 = 22: pad to 43136 (+0.1%) |
| mHC `fn` | `[24, 20480]` fp32 x 2 sublayers = 3.93 MB/layer, **replicated** | 157 MB/token on every rank |
| `wo_a` | bf16 (as declared) 8192 x 4096 | 67.1 MB/layer total |
| AR payload | 5120 fp16 = 10 KiB per call, 2 calls/layer, 80/token | 20 tiles of 256 rows per token; **`M=6` = 120 tiles > the 64-tile flag stride** (section 5.2) |
| `markov_rank` 256 | fp16 row = 512 B = 32 x `dwordx4` | 64 lanes/row = 50% idle; use 32 or 16 lanes/row |

Lane utilisation (wave64, one `dwordx4` = 16 B per lane per load, `model/lanes.py`):

| tensor (per GPU) | B/row | `x4` | util @ 64 / 32 / 16 / 8 / 4 lanes per row | pick |
|---|---:|---:|---|---|
| routed `w1/w3` Q2 g64, K = 5120 | 1600 | 100 | 78 / 78 / 89 / 96 / 100% | 8 lanes (96%) or 4 |
| routed **`w2` Q3 g64, K = 768** | 336 | 21 | **33** / 66 / 66 / **88** / 88% | **8 lanes/row, 3 loads** |
| shared `w2` W4, K = 768 | 432 | 27 | 42 / 84 / 84 / 84 / 96% | 4 lanes |
| `wq_b` FP8, K = 1280 | 1280 | 80 | **62** / 83 / **100** / 100 / 100% | 16 lanes |
| `wq_b` W4, K = 1280 | 720 | 45 | 70 / 70 / 94 / 94 / 94% | 8 lanes |
| `wo_b` W4, K = 3072 (rank 2: 2048) | 1728 (1152) | 108 (72) | 84 / 84 / 96 / 96 / 100% | 8 lanes; rank 2 at 8 lanes |
| `wq_a`, `wkv`, `wo_a`, LM head (FP8) | 5120 / 4096 | 320 / 256 | 100% at every width | 64 lanes |
| markov row fp16 | 512 | 32 | **50** / 100 / 100 / 100 / 100% | 32 lanes |

---

## 3. Calibrated `M=1` model

### 3.1 Bytes per GPU per token (critical rank, MB)

| component | P (as packed today) | E (mixed trunk) | O (all W4A4) |
|---|---:|---:|---:|
| routed experts, 6 x Q2/Q3 g64 | 1,002.7 | 1,002.7 | 1,002.7 |
| attention trunk | 2,579.5 (FP8, `wo_a` bf16) | 1,548.6 (`wq_a`/`wkv`/`wo_a` FP8; `wq_b`/`wo_b` W4) | 1,167.9 |
| shared expert | 471.9 (FP8) | 265.4 (W4) | 265.4 |
| mHC `fn` fp32, replicated | 157.3 | 157.3 | 157.3 |
| router fp32, replicated | 131.1 | 131.1 | 131.1 |
| LM head shard (43,094 rows) | 220.6 FP8 | 124.1 W4 | 124.1 |
| indexer, compressor, KV (estimate) | 60 | 60 | 60 |
| **total** | **4,623** | **3,289** | **2,908** |
| floor at 715 / 841.6 GB/s | 6.47 / 5.49 ms | **4.60 / 3.91 ms** | 4.07 / 3.46 ms |

Attention per layer per GPU: `wq_a` 6.55 M weights (replicated), `wq_b` 22/64 x 41.94 M, `wkv` 2.62 M, `wo_a` 3/8 x 33.55 M, `wo_b` 3/8 x 41.94 M.
FP8 = 1 B/weight; W4A4_dot8 = 0.5625 B/weight (4 bit + fp16 scale per 32). `wq_a` and `wkv` stay FP8 in E because Opus D measured that error in the KV-producing projections persists in the cache
(`attn_kv_a_mqa W4: "No. The error persists in the latent KV cache"`).

### 3.2 Per-layer and 40-layer breakdown (E, with the P and O ranges)

Model: `kernel_us = fixed + bytes / BW`. `fixed` includes the kernel's grid barriers (Hy4 GridBar 34.7 us/layer, 1.456 ms/token) and is anchored on Hy4 measured kernels;
`BW` is the marginal streaming rate that fits Hy4's MLA / FFN-pre / FFN-post points (slope 2.5 to 3.9 us/MB, i.e. 255 to 400 GB/s; fixed about 38 us/kernel).

| phase | anchor (measured) | E us/layer | **E x 40 (ms)** | P x 40 | O x 40 |
|---|---|---:|---:|---:|---:|
| **mHC + norm** (hc_pre/post x2, Sinkhorn 20 it, rmsnorm, q/kv norm) | Hy4 Norm/HC/Q 49 us/layer (2.069 ms/42); Qwen hc phases 57 to 71 us/layer; hc_dim 20480 vs Hy4 12288 -> x1.1 | 54.0 | **2.16** | 3.00 | 1.52 |
| **MLA + KV-share + `o_lora`** (`wq_a`, `wq_b`, `wkv`, sparse attn window 128 + top-512, `wo_a`, `wo_b`, indexer/compressor amortised) | Hy4 MLA 136 us after Opus Y at 35.7 MB: fixed 45 + 391 GB/s; +10 for the two-stage grouped `o_lora` and 3/3/2 skew | 154.3 | **6.17** | 11.80 | 3.94 |
| **router** (sqrtsoftplus, top-6 of 160) | Hy4 RouterTopK 20 us/layer standalone for 6.3 MB; DS41 3.3 MB; fused it disappears | 10.0 | **0.40** | 0.80 | 0.16 |
| **6-expert MoE dot8** (Q2 `w1/w3`, Q3 `w2`, 25.07 MB) | Hy4 `moe_iq` 86.4 us at 10.52 MB = 122 GB/s LUT; DS41 fixed 25 + 400 GB/s | 87.7 | **3.51** | 5.41 | 2.47 |
| **shared expert** (W4, 6.6 MB) | Hy4 FFN-pre 77.8 us + FFN-post 50 us; overlap per Opus J | 32.1 | **1.28** | 2.37 | 0.83 |
| **BAR0 AllReduce** (2 per layer, 10 KiB) | 12.09 us probe @ 6 KiB; Hy4 7.7 us in-kernel + 5 us flag wait | 26.0 | **1.04** | 1.52 | 0.64 |
| **AQL gaps** (4 boundaries x 4.7 us) | Hy4 0.80 ms / 170 | 18.8 | **0.75** | 0.75 | 0.38 |
| **layers subtotal** | | **383** | **15.31** | 25.65 | 9.93 |
| LM head + `hc_head` + argmax | Hy4 `head_straight_q4` 136 us; Qwen lm_gemv 624 GB/s | | 0.30 | 0.50 | 0.20 |
| Engram GPU (2 layers x ~100 us) | Hy4 `engram_block` 100.6 us x 4 layers | | 0.20 | 0.30 | 0.12 |
| **Engram NVMe stall** | section 5 | | **0.05** | 0.33 | 0.00 |
| host pre + post | Hy4 0.173 + 0.021 ms | | 0.20 | 0.30 | 0.17 |
| **TOTAL** | | | **16.06 ms = 62.2 tok/s** | 27.08 = 36.9 | 10.42 = 95.9 |
| HBM2 floor on those bytes | | | 4.60 ms @ 715 GB/s | 6.47 | 4.07 |
| **realistic / floor** | | | **3.5x** | 4.2x | 2.6x |

Where the time is: in E, 52% of the layer time is `fixed` (199 us: barriers, serial chains, AR, launch gaps) and 48% is bytes (184 us). Moving to O removes bytes; removing `fixed` is what the Hy4 history shows is worth the most.

### 3.3 Independent cross-checks (all within about 15% of E)

| method | prediction | reasoning |
|---|---:|---|
| **R1, Hy4 ms-per-GB:** 12.35 ms / (2.18 to 2.44 GB) x 3.289 GB x 40/42 | **15.8 to 17.8 ms** | same kernel family, same TP=3 and BAR0 path |
| **R2, Hy4 per-layer wall:** 294 us x 40, scaled by E bytes/layer 82 MB vs Hy4 about 58 MB | 13.6 ms (if 62% of the time is fixed) to 16.6 ms (if all bytes-proportional) | per-layer scaling |
| **R3, Qwen floor + bytes:** 230 us/layer (9.2 ms GPU / 40 layers) + (82 MB - about 15 MB) at 400 GB/s = 167 us | 397 us/layer = 15.9 ms | Qwen is also 40 layers with replicated hc and shows the latency floor directly. **The 15 MB Qwen per-layer bytes is my estimate (about 0.6 GB/GPU/token); the archives do not state it** |
| E (this model) | **16.06 ms** | |

The Qwen number is the important one: a 40-layer model with almost no bytes still takes about 230 us per layer. DS41 starts from that floor.

---

## 4. `M=6` DSpark

### 4.1 Per-step structure (E)

`M = 1 anchor + 5 drafts`. Dense phases read weights once (Hy4 `ds-m6-verify-superopt` s3b verified weight-once); MoE reads the **union** of selected experts.

| term | `M=1` | `M=6` (E) | basis |
|---|---:|---:|---|
| unique experts per layer U | 6 | **26.3** of 36 selections (independent 32.8, x 0.80 measured Qwen correlation) | Qwen `U = 12.62` vs 15.75 |
| routed MoE us/layer | 87.7 | **268.9** = 25 + 26.3 x 4.178 MB / 450 GB/s | Hy4 model: BW 175 -> 300 -> 400 GB/s as units grow |
| mHC + norm | 54.0 | 59.4 | x 1.10 |
| MLA + `o_lora` | 154.3 | 169.3 | +15: 6 q rows, 6 x indexer top-k on 8 layers (Hy4 +0.55 ms / 42) |
| router | 10 | 10 | weight-once |
| shared expert | 32.1 | 32.1 | weight-once |
| BAR0 AR, 2 per layer | 26 | **56** = 2 x (2.5 us + 6 x 37 KB / 8.7 GB/s) | Hy4 fit; 28 us each |
| AQL gaps | 18.8 | 18.8 | same launch count (**if** the fused batch path exists) |
| **per layer** | 383 | **615 us** | |
| x 40 layers | 15.31 | **24.58 ms** | |
| LM head 6 rows + tropical argmax | 0.30 | 0.38 | `vj_verify_lmhead_tropical_bf16_m6` (72 VGPR, 3 waves; w6 audit) |
| Engram GPU | 0.20 | 0.20 | |
| **Engram NVMe stall** | 0.05 | **0.95** | section 5 (144 layer-1 rows at 87 k rows/s) |
| host | 0.20 | 0.20 | |
| **verify** | 16.06 | **26.31 ms** (1.64x `M=1`) | |

### 4.2 DSpark draft cost

| item | E | basis |
|---|---:|---|
| 3 layers x 449 us | 1.35 ms | per layer at `M=5`: mHC 57, MLA 164, router 8, MoE 131 (11.5 unique of 128 experts; Qwen correlation 0.8; **assumes drafter experts are packed like the backbone, which no worker has verified**), shared 32, AR 2 x 24, gaps 19 |
| LM head, TP=3 tropical argmax, `M=5` | 0.35 | w6 kernel, 72 VGPR, 3 waves, never run |
| Markov steps (5 sequential, rank 256) | 0.08 | 32-lane rows |
| host handoff | 0.30 | Qwen host 0.14 + 0.14 |
| **modelled** | **2.08 ms** | |
| unmodelled slack (never-executed kernels; Hy4's 33 ms verify gap is the cautionary tale) | +0.52 | |
| **E draft** | **2.6 ms** | P = 7.0 (Hy4-DFly2 measured unsharded rate, scaled), O = 1.8 |

If the drafter ends up **unsharded on one card like Hy4's DFly2** (13.55 ms/step measured for 3.94 GiB at about 312 GB/s), expect about 6 to 8 ms for DSpark's 2 to 2.4 GB active read.
That alone moves the E step from 28.9 to about 33 ms.

### 4.3 Throughput vs tau (E; P and O in section 0.1)

| | tau 1.9 (live Hy4) | **2.5** | **3.0** | **3.5** | **4.0** |
|---|---:|---:|---:|---:|---:|
| step = 26.31 verify + 2.6 draft | 28.91 ms | 28.91 | 28.91 | 28.91 | 28.91 |
| **tok/s, E** | 65.7 | **86.5** | **103.8** | **121.1** | **138.4** |
| vs raw `M=1` 62.2 tok/s | 1.06x | 1.39x | 1.67x | 1.94x | 2.22x |
| ms per emitted token | 15.2 | 11.6 | 9.6 | 8.3 | 7.2 |
| tok/s, P (49.82 ms step) | 38.1 | 50.2 | 60.2 | 70.3 | 80.3 |
| tok/s, O (18.84 ms step) | 100.9 | 132.7 | 159.2 | 185.8 | 212.3 |

Break-even tau (spec = raw) = 1.80 (E). On measured Hy4 acceptance (1.63 to 2.10) DSpark is **roughly neutral to +6%**; it pays only when acceptance reaches the no-think regime.

**The sensitivity that matters most.** If DS41's `M=6` path inherits Hy4's *measured* fast-batch ratio (52.60 / 12.35 = **4.26x**) instead of the structural model, verify becomes
4.26 x 16.06 = 68.4 ms and step = 71.0 ms: tau 2.5 / 3.0 / 3.5 / 4.0 gives **35 / 42 / 49 / 56 tok/s, every one below raw `M=1` (62 tok/s)**; break-even tau = **4.42**.
Closing that gap is the whole game for `M=6`, which is why checklist item 3 is ranked where it is.

---

## 5. Engram NVMe stall (the "150 us window")

Measured by w5 (`w5-engram-iouring/REPORT.md`, CPU-only, synthetic distribution-faithful rows, real NVMe INTENSO): `M=1` 48 rows p50 **638 / 665 us**, p99 **873 to 917 us**;
`M=6` 288 rows p50 **2.86 to 3.08 ms**; device saturates at **74 to 101 k rows/s** from QD 3 up; single 4 KB O_DIRECT read 110 us mean / 55 us min; 512-B alignment moves 5.6x fewer bytes than 4 KB at the same latency.

* **Layer-1 rows are what matter.** Layer-14 rows (24 per position) have a window of 13 layers, 5 ms at `M=1` and 8 ms at `M=6`, and are always hidden. Only the 24 x `M` layer-1 rows sit on the critical path.
* **Window.** w5 assumed layer 0 = 150 us. My calibrated layer is 383 us (E), but the real window also includes the host's pre-GPU phase: the token id is known as soon as the previous step's argmax is downloaded
  (Qwen download 0.05 ms, embedding 0.14, upload 0.14; Hy4 `pre_us` 0.173 ms), so the prefetch can be issued **before layer 0 launches**.

| case | rows needed | time at 87 k rows/s + 80 us | window | stall | lever |
|---|---:|---:|---:|---:|---|
| `M=1`, w5's 150 us window only | 24 | 0.356 ms | 0.150 | **0.21 ms** (0.25 at 74 k rows/s; the P column uses 0.33 to cover p99 tails) | |
| `M=1`, host-pre 0.17 + L0 0.38 | 24 | 0.356 | 0.55 | **0.00** | issue at token-download time |
| `M=6`, w5 window | 144 | 1.73 | 0.150 | 1.58 | |
| **`M=6`, host-pre 0.17 + L0@M=6 0.62** | 144 | 1.73 | 0.79 | **0.95 ms** (model value) | |

**Host-RAM hot-n-gram LRU cache, break-even hit rate** (rows of 264 B; 1 M entries = 264 MB; the host has 62 GiB with 52 GiB available):

| case | hit rate needed to remove the stall entirely |
|---|---:|
| `M=1` with the w5-only 150 us window (74 k rows/s) | 78% |
| `M=1` with the host-pre window | 0% (not needed) |
| `M=6` with the w5-only window | 96% |
| **`M=6` with the host-pre window** | **57%** |

Hit rate cannot be measured offline (the real Engram shards are absent; w5 used a synthetic uniform stream). The cache is a hypothesis: it works only if the 99,092-entry compressed vocab makes bigram and trigram hashes recur.
A 16 M-entry cache is 4.2 GB of host RAM. The `M=6` stall is 0.95 ms of a 28.9 ms step (3.3%), so the cache is worth up to about +3.4 tok/s at tau 3.

Two measured platform facts from w5 that change the plan more than any cache does: **`IORING_OP_READ_FIXED` returns `-EFAULT` on kernel 7.0.0-44** (use plain `READ` with `O_DIRECT`),
and **`ntfs3` rejects the fixed-buffer path**, so put the tables on an ext4 or XFS partition of the NVMe. The tables are currently on `$MNT/e`, a 247-IOPS HDD (about 195 ms per token).

---

## 6. What would falsify this model, and the first measurements to take once a GPU slot is authorised

(Not done here. Listed so the first slot answers the most expensive uncertainties.)

1. **MoE dot8 marginal bandwidth at 25 MB per layer** (E assumes 400 GB/s, P 250, O 600). One launch microbench on one card answers it. This is 3.5 ms of the 16.06.
2. **`M=6` verify vs `M=1` ratio.** E assumes 1.64x; Hy4's measured structure is 4.26x. A single `M=6` verify step with `VJ_BAR0_AR_BATCH=1` and a `[xray]` capture decides between them.
3. **Unique experts U** at `M=6` on real 160-expert routing. The whole MoE term scales with it (26.3 modelled).
4. **mHC fixed cost** (E 54 us/layer). Hy4 measured 49, Qwen 57 to 71.
5. **Engram layer-1 arrival time** with rows on ext4, issue-at-download.
6. **Drafter bytes and packing.** No worker has established how the 3 x 128 DSpark experts will be quantised. By my arithmetic they are 3.8 GB (Q2/Q3-class) to 13.6 GB (FP8) of the 12.5 to 14 GiB trunk-plus-DSpark estimate, and the draft cost and the HBM headroom both depend on it.

## 7. Source index

* `$HOME/vj_xray_reports/`: `ALL_XRAY_RUNS.md` (Runs 1 to 4B), `FIVE_DECODE_PATCHES_AND_THROUGHPUT.md`, `INDEPENDENT_BOTTLENECK_AUDIT.md`, `run4_v3_deep.md`
* `genesis-exp/runs/*.log`, `runs/xray-pass{11,13-buckets,15-buckets,21b-70toks,25b-73toks}/xray_raw.jsonl` (aggregated by me), `runs/flint-*.log`, `runs/ling*.log`
* `genesis-exp/docs/MI50-LARGE-MODEL-RUNBOOK.md`; `genesis-exp/src/docs/kb/THEORY.md`; `src/docs/qualification/{SCORECARD_TP3,EXPERIMENT_LOG}.md`
* `genesis-v2/`: `ds-audit-optimizations-status/AUDIT_REPORT.md`, `opus-d-300tok-arch`, `opus-r-aql-c2-chain`, `opus-u-rank-parallel-submit`, `opus-w-vram-kernargs`, `opus-y-mla-absorb-overlap`,
  `opus-z-moe-iq-bw-push`, `opus-aa-ffn-pre-post-cut`, `opus-ah-fast-batch-slot1-doubling`, `ds-fast-batch-to-20ms`, `ds-m6-verify-superopt`, `ds-mtp-verify-pipeline`, `ds-ling-q4k-q6k-moe-fast`,
  `opus-ae/ag-dfly2-*`, `ds-fix-*`. `opus-ac-fast-m6-verify` has no SUMMARY (agent hit a 5-hour limit); `opus-ling-integrate-all` produced none.
* DS41: `DS41-1214-MEMORY.md`, `w2-pack-prep/PREP_REPORT.md`, `w3-router-mhc/REPORT.md`, `w5-engram-iouring/REPORT.md`, `w6-dspark-m6/AUDIT.md`, `w4-mla-kvshare/` (no report), `$MNT/e/models-test/deepseek-v4.1-flash-1214/{config.json,inference/model.py}`.
