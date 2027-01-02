# Getting 2× MI50 to 60–70 t/s decode at full context

Simple action plan. Working baseline today: **~40 t/s decode at 262 K on one MI50 with Strata** (owner-reported;
consistent with our own 36.70 t/s at 65 535 ctx and 30.7 t/s steady at 128 K).

Evidence for every number below: `results/research-log-mi50.md` Q600–Q634, and
`results/2x-mi50-full-context-2026-11-09.md` (§0 correction, §10 plan).

---

## The six steps, in order

1. **Unblock the test.** Clear `run/NO-GPU-STOP`. It is the only reason none of this has been measured yet.

2. **Find out where the 40 t/s goes.** One 262 K populated-context decode with 1 Hz clocks and a kernel profile
   (`rocprofv3`). The answer picks which later step matters:
   stalls/idle → step 3 · short matvecs → step 5 · n-gram gather → step 6 · draft+verify → step 4.

3. **Free flags — ten minutes, no rebuild.** Expected together **+15–25 %**.
   - `--spec-draft-n-max 2` (or 3), not 4; `--spec-min-p` 0.5–0.75. Acceptance break-even is 41–42 %.
   - `-b 8192 -ub 8192`.
   - Power cap 140–180 W with **memory clock raised to 1150** — the memory clock is the knob that matters;
     on this card 140 W + mclk 1150 matched 300 W on decode (32.40 vs 34.05 t/s).
   - Confirm the 26.8 GiB n-gram table is **resident in RAM**, not paged from disk: disk-paged placement costs
     500 → 224 t/s prefill and 37 → 18 t/s decode.

4. **Two small patches for this exact model.** Expected **+8 % then +6–10 %**.
   - Grouped RMSNorm on the MTP draft head — 8 lines in `src/models/qwen4exp.cpp`, **+8.4 %**, acceptance
     86.6 → 92.2 %.
   - Port of upstream `#27977` (six commits, zero conflicts) — **+6.2 % at 35 K, +10.4 % at ~105 K**, GPU
     utilisation 84 → 92 %; it stops the CPU starving the GPU.

5. **Install card 2 and change the split mode to `tensor`, not `layer`.** This is the correction that came
   out of the 2026-11-09 measurements. Layer split is a *sequential pipeline* — card 0 runs layers 0–23 and
   then card 1 runs 24–47 — so per-token time is unchanged; the measured gain on two devices here is only
   **+14–19 %** (MI50 + 3070, `-ts 42/6` vs single: 29.19 vs 25.56 t/s) and comes from aggregate VRAM and
   clock headroom, not from parallelism. Tensor split is the only topology that runs both cards' kernels at
   the same instant, and it is worth up to **2×**.

6. **Verify the kernels are coarser than ~22–32 µs before trusting the tensor split.** Measured law: to get
   η = 1.8 you need one-card kernels ≥ 22 µs; η = 2.0 needs ≥ 32.5 µs; at 8–12 µs kernels the split only
   buys 1.4–1.5× and can even lose. One expert matvec per layer is ~31 MB ≈ 42 µs at 80 % of peak, which is
   inside the band — *if the expert path is fused into one kernel per layer*. If it is fragmented into
   hundreds of per-expert launches, fix the fusion first; cards will not help.

Steps 3–6 compound to roughly **60–70 t/s only on the tensor-split path**. On layer split the honest ceiling
at full context is **~35–45 t/s**. Full derivation: `results/roofline-2card-model-2026-11-09.md`.

---

## Why it works — the measured model (supersedes the 14 %-of-roofline estimate)

Two laws were measured on this card on 2026-11-09 (`run/bench/bwm2.hip`, and a least-squares fit to the
Coder IQ1_M decode rows):

**Law 1 — bandwidth needs coarseness.** Peak read **911 GB/s (89 % of 1 024)** at 64 MiB with 15 360
blocks; 72–79 % once a kernel is ≥ 16 MiB / ≥ 20 µs; 36 % at 5.7 µs; under 10 % below 4 µs. Launch floor
1.86 µs. PCIe 3.0 ×16 measured **14.2 GB/s each way**. The card idles at **mclk 350 MHz** and ramps to
1 000 under load.

**Law 2 — decode time is linear in depth:**

```
t(ms/token) = 21.85  +  6.32e-5 × D          (Coder IQ1_M, --kv int8, whole KV in VRAM)
```

- 21.85 ms is depth-independent: routed-expert weight streaming, dense layers, MTP, overhead → **45.8 t/s
  asymptote**.
- 6.32e-5 ms/token is the KV term: 12 KiB per context token at **194 GB/s effective (19 % of peak)**.
- At 262 144: **26.0 t/s** with int8 KV, **33.2 t/s** with q4_0 KV.
- **CORRECTED:** the steady-state 262 K measurement is **32–41 t/s**, not 10.71. The 10.71 row is
  cold-prefill, single-request and 64 tokens, and `results/benchmarks.md:1040-1056` supersedes it
  (34.5 / 37.0 / 36.4 / 36.2 / 38.8 / 35.6 t/s at the same 11 536/12 288 slots). There is **no capacity
  cliff at 262 K**; the model's 26–33 t/s prediction brackets the measurement instead of being contradicted
  by it.

Consequences, in order:

- **The 262 K baseline is healthy at ~36 t/s**, so 60–70 t/s is a **×1.67–1.94 parallelism** requirement,
  not a capacity rescue. Residency work is worth nothing extra at steady state.
- **Layer split adds nothing structural**; it only buys the residency headroom above.
- **Tensor split is worth up to 2×**, capped by η(τ) from Law 1 — the reason step 6 exists.

---

## Evidence appendix

| Claim | Number | Where |
|---|---|---|
| 2 cards, same engine, same file | 36.7–40 → **45.7 t/s** @128 K | Q620 |
| 4 cards, one user | **62 t/s** | Q615 |
| MTP n-max 6 → 2 | **+19 %** | Q617 |
| MTP acceptance break-even | **41–42 %** | Q617 |
| qwen4exp draft-head RMSNorm | **+8.4 %**, acc 86.6→92.2 % | Q634 |
| `#27977` slow loops | **+6.2 % @35 K, +10.4 % @105 K**, util 84→92 % | Q634 |
| `-b/-ub` sweep | +19.6 % prefill, −3.6 % decode ⇒ **+9.3 % e2e** | Q634 |
| turbo3 KV on qwen4exp | parity speed, **+2.56 % PPL**, −341 MiB | Q634 |
| Memory clock 1000→1150 @140 W | 32.40 vs 34.05 t/s at 300 W (**−4.8 %**) | Q626 |
| Kernel-duration / bandwidth curve | 10.4 % <15 µs · 44.9 % @120–300 µs | Q634 |
| n-gram disk-paged vs resident | 224 vs 500 t/s prefill, 18 vs 37 t/s decode | Q618 |
| Fused gate/up MoE matvec | **+6.8 %** two MI50 `-sm layer` | Q631 |
| Verify-batch small-T path | **+41 %** at 4-token verify | Q631 |
| Expert-cache residency 65→73 % | 20.6 → 21.96 t/s | our 2026-11-08 log |

## Status of these claims

- **Measured on this box:** the one-card baselines (36.70 t/s @65 K, 30.7 t/s steady @128 K), the
  clock-decay and power/thermal behaviour, the residency rows.
- **Measured on other MI50 rigs:** every t/s row in the appendix above, and the 2-card delta.
- **Not measured anywhere on our hardware:** the compound 60–70 t/s figure. It is the product of the
  individual published deltas discounted for overlap. Steps 3–5 have never been run end-to-end here, the
  `#27977` port is not on our tree, and step 6 has never been tried on two cards.

---

## Correction after measuring (2026-11-09, same day, later) — read this before step 5

The measurement of `gfx_act_pct` / `umc_pct` during pure decode changed two things in the plan above.

**1. Decode is issue-bound, not bandwidth-bound.** Pure decode (no prefill) shows compute **100 %** busy and HBM
at **6 %** (median, 14 samples; `results/flash-20261109-123957-decode-only-4k.csv`). So:

- The granularity caution in step 6 is **moot for a tensor split** — kernels are not DRAM-starved, so halving
  their bytes does not drop them into the low-efficiency region. η ≈ 1.8–1.9 is genuinely available.
- But **fusion and repacking cannot deliver the 2.2×** that 60–70 t/s at 262 K needs; they are instruction
  levers worth the published +5 %…+41 %.
- **Quant choice should optimise instructions per weight, not bytes.** With HBM 94 % idle the model can afford
  4–8× more bytes, so a cheaper-to-unpack format at higher bitrate can be faster than IQ1_M here. IQ1_M has
  been forced by VRAM, not by speed.

**2. The tensor-split engine already exists — but not in the main engine.** Strata's main engine's multi-GPU
mode is a layer split, and its own doc says a split "can add capacity without adding speed"
(`~/src/strata-0.2.12/docs/MULTI_GPU.md:20`). Separately, the tree ships **`src/split/` ("fnx"), a genuine
tensor-parallel engine for this exact model**: "Every layer runs on every card … Two sums across the cards per
layer" (`src/split/src/model.hpp:1-3`), enabled with `-DSTRATA_BUILD_SPLIT=ON`. It targets CUDA sm_86 or HIP
gfx1201 and uses WMMA for its expert-prompt and attention tiles, so **gfx906 needs a port**; it exchanges
through page-locked host memory and explicitly forbids peer access
(`src/split/CMakeLists.txt:9-11`), so P2P is not on its path.

| option | Effect | Evidence |
|---|---|---|
| `src/split/` (fnx) tensor split, after a gfx906 port | true per-layer parallelism, η ≈ 1.80 | `model.hpp:1-3`; §0.4 of `docs/2card-tensor-split-flash-next-plan.md` |
| main-engine layer split (`--layer-split`) | capacity only, no per-token gain | `MULTI_GPU.md:20` |
| `--pipeline-windows 2` (manual off-RDNA4; with two stages it needs `mtp_first`) | overlaps successive verify windows, bounded by MTP acceptance | `generate.cpp:5654` ("with two stages it loses"), `:5684`; +17–23 % on 2× Arc B65 |
| `--peer-device` / `--expert-cache-device1..3` | second card as an expert tier | needs P2P |

Revised expected numbers at 262 144:

| configuration | predicted |
|---|---|
| 1 card, measured steady state | **32–41 t/s** |
| 2 cards, layer split + pipeline windows | ~40–48 t/s |
| 2 cards, **fnx tensor split, η≈1.80** | **~65 t/s** |

**So the 60–70 target belongs to the fnx tensor-split path**, and the work is a gfx906 port of an existing
engine, not new parallelism design. The full work plan, with acceptance criteria and gates, is
`docs/2card-tensor-split-flash-next-plan.md`.

Steps 1–4 are unchanged and still worth doing first: they cost nothing but a rebuild and apply on either engine.
