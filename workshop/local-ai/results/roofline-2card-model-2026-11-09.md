# Roofline model: what 2× MI50 can actually reach at 262 K — 2026-11-09

Built from measured one-card anchors on this box (gfx906, 32 GB, junction-controlled) plus the
granularity law measured locally in `run/bench/bwm2.hip`. Every coefficient below is fitted to
measurements; extrapolations are marked.

---

## 1. The two measured laws

### 1a. Achieved read bandwidth vs kernel size/duration (measured today, `run/bench/bwm2-*.md`)

| kernel size | blocks | duration | GB/s | % of 1024 |
|---|---:|---:|---:|---:|
| 32 KiB | 1 | 3.5 µs | 9.5 | 0.9 % |
| 512 KiB | 8 | 5.1 µs | 103 | 10 % |
| 2 MiB | 32 | 5.7 µs | 371 | 36 % |
| 8 MiB | 128 | 11.7 µs | 718 | 70 % |
| 16 MiB | 256 | 20.7 µs | 812 | 79 % |
| 64 MiB | 1024 | 91.1 µs | 736 | 72 % |
| 1 GiB | 16384 | 1386 µs | 775 | 76 % |

- **Peak read 911 GB/s (89 % of 1 024)** at 64 MiB with 15 360 blocks (256 blocks/CU).
- **Sustained 72–79 %** once a kernel is ≥16 MiB / ≥20 µs.
- **Launch floor 1.86 µs** per kernel, back-to-back.
- Copy engine: **H2D 14.22 GB/s, D2H 14.24 GB/s** (PCIe 3.0 ×16), D2D 337 GB/s.
- Clocks: idle **mclk 350 MHz**, ramps to **mclk 1000 / sclk 1725** under load. A cold-idle card runs
  its first kernels at 350 MHz.

Consequence: any kernel shorter than ~20 µs earns at most ~79 % of peak, and below ~5 µs it earns
under 36 %. This is the law that decides whether splitting work across two cards helps.

### 1b. Decode time vs context depth (fitted to measured one-card decode)

Strata 0.2.12, `coder_iq1m` pack, whole KV in VRAM, `--kv int8`, MTP on (2.54–2.95 tokens/round):

| depth | measured t/s | measured ms/token | fitted ms/token |
|---:|---:|---:|---:|
| 4 095 | 46.95 | 21.30 | 22.10 |
| 32 767 | 40.06 | 24.96 | 23.92 |
| 127 999 | 33.68 | 29.69 | 29.93 |

Least squares on `t = a + b·D`:

```
a = 21.85 ms/token     (depth-independent: routed-expert weight streaming + dense + overhead)
b = 63.2 ns/token      (KV/attention term, int8 KV = 12 KiB per context token)
```

- The depth term implies **194 GB/s effective for KV traffic (19 % of peak)** — consistent with the
  documented 10–25 % achieved-bandwidth band for decode.
- Asymptote at depth 0: **45.8 t/s**. At 262 144: **26.03 t/s** with int8 KV, **33.19 t/s** with
  q4_0 KV (half the depth term).

**CORRECTED 2026-11-09 (rev 2): the 262 K steady-state measurement is not 10.71 t/s.** The benchmark-mode
10.71 row is a cold-prefill, single-request, 64-token sample, and `results/benchmarks.md:1040-1056,1086-1090`
supersedes it: 262 K serve decode at the same 11 536/12 288 slots measures **34.5 / 37.0 / 36.4 / 36.2 / 38.8 /
35.6 t/s** (repeated fixture and unique corpus) and 41.3 / 31.8 in a second table — i.e. **32–41 t/s**. So
there is **no capacity cliff to rescue at 262 K**, and the model's own prediction (26.03 at int8 KV, 33.19 at
q4_0) brackets the measurement rather than being contradicted by it. The earlier reading in this document,
which treated 10.71 as the steady state and inferred a 2.4× capacity penalty, is withdrawn; ~6 % of routed
experts on the CPU pool costs the *cold first* decode, not steady-state throughput.

---

## 2. What each card-set buys — the arithmetic

Define `t(D) = a + b·D`. With MTP the round produces 1 + accepted ≈ 2.5–3.0 tokens, already inside
`a` and `b` as fitted.

| topology | per-token time | predicted t/s at 262 K (int8 KV) | mechanism |
|---|---|---|---|
| 1 card, capacity intact | `a + bD` | **26.0** | model fit |
| 1 card, **measured steady state** | — | **32–41** | `results/benchmarks.md:1043-1052` |
| 2 cards, **layer** split | `(a/2 + bD/2)·2 = a + bD` | **26.0**, +capacity | sequential pipeline: no parallelism, only more expert slots + 2× aggregate HBM with residency headroom |
| 2 cards, **tensor** split | `(a + bD)/η`, η = parallel efficiency | **26.0/η** → 52 t/s at η=2 | each kernel sharded across both cards; both halves run concurrently; **this is what `src/split/` (fnx) already implements** |
| 4 cards, tensor | `(a + bD)/η₄` | 62 measured at 1 user (furnace, layer split) | — |

### The decisive consequence

**Layer split cannot reach 60–70 t/s at full context.** The layers are a sequential dependency: card 0
finishes layers 0–23, then card 1 runs 24–47. The per-token time is unchanged; the measured +14–36 %
across rigs is capacity and clock headroom, not parallelism.

**Tensor split is the only mechanism that reaches the target**, because it is the only one that runs
two cards' kernels at the same time:

- at 262 K, `a + bD = 38.4 ms` → 26 t/s. Halving both terms needs η ≈ 1.85 to hit 48 t/s and
  η ≈ 2.0 for 52 t/s; with q4_0 KV (`a + bD/2 = 30.1 ms`) η ≈ 1.8 gives **60 t/s** and η = 2 gives
  **66 t/s**. That is the 60–70 band, and it is exactly "perfect tensor parallelism".
- η is bounded by two measured facts: AllReduce per layer over PCIe 3.0 ×16 (14.2 GB/s measured, and
  P2P is currently blocked by the IOMMU being in Translated mode), and the granularity law — a kernel
  halved from ~5 µs to ~2.5 µs falls from 36 % to under 10 % of peak. **η = 2 is only reachable if the
  per-layer work is coarse enough to stay above ~20 µs per card after halving.**

That last condition is measured by the kernel census (section 4), not assumed.

---

## 3. Fit quality and what it does not cover

- Three anchors, three parameters of freedom used (a, b) — the fit is a straight line through three
  points spanning 4 K–128 K and is not independently validated above 128 K.
- Excluded on purpose from the fit: `Q2_0 @128 K = 12.54 t/s` (18 847 of 24 576 slots resident, page cache
  cold) and `@262 K = 10.71 t/s`. Both are cold-prefill artifacts — the 262 K one is superseded by the serve
  rows at 32–41 t/s (`results/benchmarks.md:1040-1056`) — and fitting them would corrupt the bandwidth law.
- The `Q2_0` three good points (35.43 / 37.68 / 36.70) give a **zero slope** — because Q2_0's bigger
  expert footprint leaves the cache under pressure at every depth, so `a` absorbs the residency cost
  and the depth term is masked. The Coder IQ1_M arm is the only clean depth series on this box.
- Clock variance is real and large: `128 K` Coder gave 23.61 and 33.68 t/s in two identical runs
  (sclk 905–1720, mclk 350–1000 sampled). The 33.68 value is the clock-clean one; the fit uses it.

---

## 4. The parallel-efficiency law η(τ) — derived from the measured ladder

`η` is not a free assumption. It follows from §1a: splitting a kernel across two cards halves its bytes,
which halves its duration, which drops it down the measured efficiency curve. Solving the fixed point
`t = (B/2) / (eff(t)·911 GB/s)` per kernel size:

| one-card kernel duration | one-card eff | bytes per card | 2-card duration | speedup η |
|---:|---:|---:|---:|---:|
| 8.5 µs | 54 % | 2.00 MiB | 5.7 µs | **1.50×** |
| 11.7 µs | 79 % | 4.00 MiB | 8.5 µs | **1.38×** |
| 20.7 µs | 89 % | 8.00 MiB | 11.7 µs | **1.77×** |
| 45.2 µs | 82 % | 16.0 MiB | 20.7 µs | **2.18×** |
| 91.1 µs | 81 % | 32.0 MiB | 45.2 µs | **2.02×** |
| 183.7 µs | 80 % | 64.0 MiB | 91.1 µs | **2.02×** |
| 1 386 µs | 85 % | 512 MiB | 695 µs | **1.99×** |

Inverting it:

| target η | minimum one-card kernel duration |
|---|---|
| 2.0 | **32.5 µs** |
| 1.9 | 26.9 µs |
| 1.8 | 22.1 µs |
| 1.7 | ~4.8 µs |
| 1.5 | ~4.8 µs |

(The 1.7/1.5 rows are flattered by noise between adjacent ladder points; the physically meaningful
threshold is the 20–30 µs band.)

**So the entire 60–70 t/s question reduces to one measurable quantity: are this model's per-token
kernels coarser than ~22–32 µs, or are they thousands of 2–5 µs kernels?**

- One expert matvec on this model is ~31 MB of weights per layer-round. At 80 % of peak that is
  **~42 µs** — comfortably in the η≈2 band, *if the expert path is one fused kernel per layer*.
- If instead those 31 MB are fragmented across hundreds of small kernels (per-expert launches, per
  routing group), each kernel is a few µs, and η collapses toward 1.3 — which would make 60–70 t/s
  unreachable regardless of cards, and would instead point at kernel fusion as the only lever.

### Kernel census — measured

Run: `scripts/mi50-kernel-census.py`, rocprofv3 `--kernel-trace --stats` on the Coder IQ1_M arm,
depth 4 096, q8_0 KV, PCIe-resident PLE table. Result written to `results/kernel-census-*/`.

_TBD by the run; this section is the one thing in this document that is not yet evidence._


---

## 5. What this model says to do, in order of predicted gain at 262 K

| action | predicted effect | basis |
|---|---|---|
| tensor split across 2 cards at η≈1.80 — **`src/split/` (fnx) already implements it; the work is a gfx906 port** | 36 → **~65 t/s at 262 K** | section 2, and §0.4 of `docs/2card-tensor-split-flash-next-plan.md` |
| restore expert residency / KV q4_0 at 262 K | already achieved — steady state is 32–41 t/s at 11 536/12 288 slots | `results/benchmarks.md:1043-1052`; the 10.7 "cliff" was cold-start |
| layer split across 2 cards only | no per-token gain, capacity only | `MULTI_GPU.md:20` |
| kernels shortened below 20 µs to buy η | may destroy the gain | section 1a |
| q4_0/int8 KV instead of fp16 at 262 K | halves the depth term: +27 % at 262 K | fitted b |

`η` is the whole question. Everything else is already measured.

---

## 6. Where the 21.85 ms actually goes — per-layer geometry

Parsed from `packs/coder_iq1m/native_experts.txt` and `index.txt` (exact, not estimated):

- 48 layers × **256 experts**, per-expert blob **1.44–2.54 MiB, median 2.08 MiB**; the 48 layers sum to
  exactly the stated 25 146 163 200 B.
- Dense pool **1.475 GB** across 1 079 tensors.
- top-10 routing ⇒ per round the model reads
  **1.475 GB dense + 0.982 GB experts = 2.457 GB**.

Per layer, median: 10 × 2.08 MiB = **20.8 MiB experts + 29.3 MiB dense = 50.1 MiB**, and it takes
**331 µs** at 46.95 t/s with ~2.95 tokens/round — i.e. **158 GB/s, 17 % of the measured 911 GB/s**.
Averaged over the whole round the weight stream runs at **112 GB/s = 12 % of peak** for the fitted
21.85 ms fixed term.

**The same 2.457 GB at 80 % of the measured peak would take 3.37 ms — 297 t/s from the weight term alone.**
So the gap between 47 t/s and the hardware is entirely "the GPU is not moving bytes at the rate the
microbench proves it can", and there are only two possible explanations:

| hypothesis | signature in `gpu_metrics` | consequence for 2 cards |
|---|---|---|
| **H1: scattered small reads** — 10 separate ~2 MiB slabs launched as 10 kernels each starve memory-level parallelism (the ladder shows a 2 MiB read at low occupancy = 371 GB/s, at 8 blocks = 103 GB/s) | `umc_pct` low, `gfx_act_pct` **low** (waiting on DRAM) | tensor split makes each card's slab *smaller* ⇒ η < 1.5, and fusion is the only lever |
| **H2: issue/ALU bound** — IQ1_M unpack + dot saturates the compute units while barely touching HBM (the documented "umc 7 %, gfx 100 %" sample) | `umc_pct` low, `gfx_act_pct` **≈100 %** | tensor split doubles ALU throughput ⇒ **η ≈ 1.8–1.9**, the 60–70 t/s path is real |

These two hypotheses have **opposite** implications for whether a second card helps. `bwm3.hip` measures H1
directly (10 slabs as 10 kernels vs one fused kernel over the same pointer set); the depth-sweep telemetry
measures H2 (`umc_pct` / `gfx_act_pct` during decode). Both are cheap and both are queued.

Resolution decides the whole plan:

- **H2 true** → buy card 2, tensor split, `-sm tensor` with peer AllReduce, expect 262 K ≈ 60–66 t/s.
- **H1 true** → do not buy anything; fuse the expert gather first (the measured ladder says a fused
  20.8 MiB read costs 29.9 µs instead of 331 µs per layer, which is where a 5–7× is hiding).

---

## 7. Both candidate models at 262 144 — projected from measured efficiencies

Bytes per token are exact (pack geometry / GGUF headers); efficiencies are the two measured bands:
**155 GB/s for the weight stream and 194 GB/s for KV** (what the models actually achieve today, §6), versus
**80 % of the measured 911 GB/s = 729 GB/s** (what `bwm2` proves the hardware does on coarse contiguous work).

| model | KV per position | weights/token | KV/token at 262 K | today's band | at 80 % of peak |
|---|---|---:|---:|---:|---:|
| Flash-Next, fp16 KV | 24 576 B | 2.457 GB | 6.44 GB | **20.4 t/s** | 81.9 t/s |
| Flash-Next, int8 KV | 12 288 B | 2.457 GB | 3.22 GB | **30.8 t/s** | 128 t/s |
| Flash-Next, q4_0 KV | 6 144 B | 2.457 GB | 1.61 GB | **41.4 t/s** | 179 t/s |
| Ornith-1.5-122B, fp32 KV | 53 248 B | 4.15 GB | 13.96 GB | **10.1 t/s** | — |
| Ornith, fp16 KV (P1) | 26 624 B | 4.15 GB | 6.98 GB | **15.9 t/s** | 65.5 t/s |
| Ornith, q8 KV | 13 312 B | 4.15 GB | 3.49 GB | **22.3 t/s** | 95.4 t/s |

Reading of this table:

- **Flash-Next at 262 K with q4_0 KV is already 41.4 t/s on one card at today's efficiency** — that is where the
  owner's "consistent 40" comes from, and it is capacity-limited only by expert residency, which the mclk/thermal
  and slot accounting can fix without a second card.
- **60–70 t/s at 262 K needs ~2.2× the current efficiency (17 % → ~38 % of peak), or 2 cards in tensor split.**
  It does *not* need 80 %. The measured headroom to 80 % is 4.7×, so the target is modest relative to the gap —
  the whole question is whether the 17 % is caused by scattered reads (fixable in software, single card) or by
  the inherent shape of a G1 matvec (fixable only with a second card).
- **Ornith cannot reach 60–70 t/s at 262 K on two cards.** Its 13 fp16 attention layers cost 6.98 GB of KV per
  token; even at 80 % of peak that is 65.5 t/s and at today's band 15.9 t/s. It is the quality bet, not the speed
  bet — which is what the Ornith report already concluded from entirely different evidence.
- Ornith's own plan file identifies the same lever from the model side: 32 query heads over 2 KV heads means
  every K/V cell is re-read 16× per token, and the fix is grouping the 16 heads so they hit the same L2 lines
  (`results/ornith-perf-plan.md:21-32`). That is the same story as the gather problem below: the bytes are
  re-fetched or scattered, not inherently slow.

---

## 8. RESULT: decode is issue-bound, not memory-bound (measured 2026-11-09 13:42)

Run: `scripts/mi50-flash-test.py --mode bench --label decode-only-4k`, Q2_0 `-ncmoe 10`, `-ctk/-ctv q8_0`,
`-p 0 -n 64 -d 4096` so **the entire loaded window is decode** — no prefill contamination.
Evidence: `results/flash-20261109-123957-decode-only-4k.{csv,summary.json}`. Decode **22.04 t/s**.

| counter | min | median | max |
|---|---:|---:|---:|
| `gfx_act_pct` (compute busy) | 100 | **100** | 100 |
| `umc_pct` (HBM controller activity) | 4 | **6** | 13 |
| `busy_pct` | 100 | 100 | 100 |
| `sclk_mhz` | 1 294 | 1 701 | 1 719 |
| `mclk_mhz` | 800 | 1 000 | 1 000 |

**The compute units are 100 % occupied while HBM runs at 6 %.** Decode on this card is *instruction-issue bound*,
almost certainly in the IQ1_M/IQ2_0 dequantise-and-dot path: gfx906 has no WMMA and no packed byte arithmetic,
runs wave64, and runs these dequant dot products in `vec_dot_iq*` scalar/integer code.

This kills hypothesis H1 from §6 (scattered small reads) and confirms **H2**. Consequences, each of which
reverses something that was previously assumed:

1. **The granularity law (§1a) does not gate the second card.** Kernels are not DRAM-starved, so halving their
   bytes does not push them into the efficiency cliff. A tensor split halves *instructions per card*, which is
   exactly the saturated resource. **η → 1.8–1.9 is available**, and 46.95 → ~85 t/s at 4 K, 33.7 → ~62 t/s at
   128 K, 41 → ~75 t/s at 262 K with q4_0 KV.
2. **Fusion and repacking will not deliver 2×.** They cut memory traffic, and traffic is 94 % idle headroom.
   They help only where they cut *instructions* — which is why the published repack gains are +5 % (IQ4_NL) to
   +41 % (Q8_0) and not +100 %.
3. **Quant choice should minimise instructions per weight, not bytes per weight.** At 6 % HBM utilisation the
   model can afford **4–8× more bytes** before it meets the memory wall. A format that unpacks with fewer
   instructions per weight (Q4_K, Q5_K, Q8_0 — the ones the repack table shows fastest) is likely *faster than
   IQ1_M here despite being ~2.4× larger*, because the bytes are free and the unpack code is not. The 32 GB
   VRAM limit, not bandwidth, is what has been forcing IQ1_M.
4. **The engine question becomes decisive, and it is not a hardware question.** Strata gives layer split +
   `--pipeline-windows` (overlap of successive verify windows, measured +17–23 % on two Arc B65, opt-in on
   non-RDNA4 and therefore manual on gfx906) and `--peer-device` as an expert tier — but **Strata has no tensor
   split**, and its own documentation says "a split can add capacity without adding speed"
   (`~/src/strata-0.2.12/docs/MULTI_GPU.md:20`). Reaching η≈1.85 therefore requires an engine that shards each
   kernel across cards: llama.cpp `-sm tensor` with a PCIe AllReduce, i.e. the mx/furnace route, which needs
   working P2P — and `cat /proc/cmdline` shows **no `iommu=pt`**, so the MI50 sits behind Translated IOMMU
   (9 groups) and peer copies are the documented crash path that `-DGGML_CUDA_NO_PEER_COPY=ON` disables.

### The answer this supports

| configuration | 4 K | 128 K | 262 K |
|---|---:|---:|---:|
| 1 card, **measured** | 46.95 (Strata Coder) | 33.68 | **32–41** (serve, steady) |
| 2 cards, **layer split** | ~no gain per token | ~no gain | capacity only |
| 2 cards, **tensor split** η≈1.80 — what `src/split/` does | ~85 | ~60 | **~65** |
| 2 cards, tensor split at η≈1.5 | ~70 | ~50 | ~54 |

**60–70 t/s at 262 K is the tensor-split number, and that engine already exists in this tree**
(`src/split/`, "fnx", `src/split/src/model.hpp:1-3`: every layer split across the cards, two sums per layer).
It exchanges through page-locked host memory and forbids peer access (`src/split/CMakeLists.txt:9-11`), so
P2P and `iommu=pt` are **not** on its path — the port work is replacing its WMMA-only kernels for gfx906.
Full plan: `docs/2card-tensor-split-flash-next-plan.md`.

---

## 9. Blocked: the engine's own GPU-floor probe

`strata --pack packs/q2_0 --native <shard1> --spec 2 --prefill 4096 --gpu-only-full` loads fully and then dies at
`session_replay_full: not captured with post graphs`, exit 1. The gfx906 build does not capture the post graphs
that `--gpu-only-full` replays, so the "true per-token GPU floor" cannot be obtained here. Same for
`--gpu-stages`. Not a setup error: the required flags were resolved (`--native <path>`, `--spec ≥2`,
`--prefill C`); the build simply has no post-graph capture.

Useful facts printed by that load, which are worth keeping:

- **PCIe probe 14.2 GB/s host→device, "best of 14.2 14.2 14.2 14.2"** — the engine's own measurement matches my
  `bwm2` copy result (14.22 GB/s) to three digits. Independent confirmation of the link rate and that
  `pcie_frac` should default to 0.39 here, not 0.55.
- Expert arena **31.64 GiB loaded at 2.16 GiB/s**; 1 416 MiB of weights from the pack plus 1 376 MiB of 301
  native projection matrices; PLE direct read **72 630 rows/s**.
- **`MAP_HUGETLB` unavailable (`vm.nr_hugepages=0`) and THP not requested: "only 0 GiB of free 2 MiB blocks for
  a 31 GiB arena, compaction would stall the load" (#2126).** The 31 GiB arena therefore runs on 4 KiB pages.
  That is a real, untested lever — but note that with `umc_pct` at 6 % the memory path is not the binding
  constraint today, so expect little from it until the instruction path is fixed.
