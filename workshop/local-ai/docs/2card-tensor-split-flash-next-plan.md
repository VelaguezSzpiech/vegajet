# Two-card Qwen3.8-Flash-Next integration: enabling the existing split engine on gfx906

**Status:** ready to execute. Blocked on **G1** (second card) for measurement; **WS1/WS2/WS3 can start now**
on one card because the port work is compilation and correctness, not throughput.
**Author:** a74857, 2026-11-09, revision 2.
**Revision 2 note:** revision 1 proposed writing tensor parallelism into Strata's main engine. That was based
on a false premise — **Strata already ships a tensor-parallel engine for exactly this model** (`src/split/`,
"fnx"). This revision replaces the premise, the work plan and several numbers. The corrections are listed in §9.

---

## 0. What is actually true, and what the target costs

### 0.1 The engine already exists

`src/split/src/model.hpp:1-3`:

> "fnx: Flash-Next (qwen4exp) split across the cards. **Every layer runs on every card**: attention and
> recurrent heads, every expert's ff width and the output vocabulary are divided; the hyper-connection mixes,
> the router and the embeddings are copied. **Two sums across the cards per layer.**"

`src/split/CMakeLists.txt:1-5`:

> "strata-split: the opt-in engine that splits EVERY layer of Qwen3.8-Flash-Next across 2-4 NVIDIA or AMD
> cards (sFNX, MIT, Copyright (c) 2026 John Fink, https://github.com/johnfink8/sfnx) … OFF by default
> (`-DSTRATA_BUILD_SPLIT=ON`), Linux + CUDA (sm_86) or Linux + HIP (`-DSTRATA_ENABLE_HIP=ON`, **gfx1201**:
> R9700, RX 9070), and nothing else in the tree depends on it."

The per-layer division is fully implemented in `src/split/src/card_split.hpp` (value-head runs, key-head
mapping, FF width in 32-value blocks, `NCARD_MAX = 8`, with `static_assert`s per supported card count).
It is driven by `src/split/tools/sfnx.cpp` through the same line protocol as `strata --serve`.

**So the task is not "add tensor split". It is "make the existing tensor-split engine compile and give
correct answers on gfx906", where the blocker is that the engine's fast paths are WMMA/Matrix-Core only
(`src/split/CMakeLists.txt:6-7`: "gfx12 WMMA for the expert prompt kernel and the attention tiles
(`src/hip/mma.h`, `moe_mma.cuh`)") and gfx906 has no WMMA.**

### 0.2 The transport is host-ring, not P2P — and that is deliberate

`src/split/CMakeLists.txt:9-11`:

> "**No card ever writes into another card's memory**: the buffers the cards exchange sums through live in
> page-locked host memory (`src/engine.cu`, `src/prefill.cu`), so no peer access is enabled, and
> `tests/split/test_split_no_peer.py` fails the build's tests if a peer API call appears in this directory."

This retires the P2P/IOMMU workstream from revision 1 as a *prerequisite*. It also means "bandwidth unlock"
means something different and more mundane: the host ring must be fed fast enough, and the arithmetic says it
can be (§0.4). `card_split.hpp:9-12` still speaks of cards being "a CUDA peer of every other" for the prompt
path — an inconsistency between a comment and the build rule that WS1 must resolve before trusting either.

### 0.3 The measured baselines (corrected — the old 262 K number was cold-start only)

| arm | context | decode t/s | source |
|---|---:|---:|---|
| Coder IQ1_M, benchmark mode, cold | 4 095 | 46.95 | `results/benchmarks.md:911` |
| same | 32 767 | 40.06 | `:914` |
| same | 127 999 | 33.68 | `:915` |
| same, **cold single request** | 262 143 | 10.71 | `:916` — **superseded**, see below |
| same, **262 K serve, repeated fixture** | 262 K | **34.50 / 37.00 / 36.40** | `results/benchmarks.md:1043-1046` |
| same, **262 K serve, unique corpus** | 262 K | **36.20 / 38.80 / 35.60** | `:1047-1052` |
| same, second 262 K table | 262 K | 8.40 cold / **41.30 / 31.80** | `:1086-1090` |

`results/benchmarks.md:1053-1056` states it directly: the benchmark-mode 262 K 10.71 t/s and the 128 K 9.20
are cold-prefill, single-request, 64-token rows and "[quote removed]"; the user-facing deep-context
decode is **32–41 t/s** at the same 11 536/12 288 expert slots.

**Therefore there is no capacity cliff to rescue at 262 K.** 36 t/s at 262 K is the number to beat, and
60–70 t/s is a **×1.67–1.94** requirement — purely a parallelism question, which is precisely what this
engine does. Revision 1's "4× capacity rescue" claim was wrong and is withdrawn.

### 0.4 The split tax, recomputed

`model.hpp:1-3` says two sums per layer; 48 layers ⇒ **96 collectives per round**. Hidden width is 2 560
(`packs/coder_iq1m/index.txt:9`, `blk.0.attn_qkv.weight … 2560 10240`); a 4-token MTP verify window is 40 KiB
of fp32 per collective.

- Volume: 96 × 40 KiB = **3 932 160 B ≈ 3.93 MB** per round.
- At the measured 14.22 GB/s host path (`run/bench/bwm2-20261109T1228Z.md`, H2D line): **277 µs**.
- Latency: 96 × ~10 µs `[INFERENCE]` ≈ **1.0 ms**.
- Total ≈ **1.28 ms** against the 21.85 ms fixed term (`results/roofline-2card-model-2026-11-09.md` §1b):
  **η ≈ 21.85 / (21.85/2 + 1.28) = 1.80.**

So the honest ceiling is **η ≈ 1.80**, giving 262 K ≈ **36 × 1.80 = 65 t/s** and 4 K ≈ 46.95 × 1.80 = 85 t/s.
The plan targets **η ≥ 1.70 (61 t/s at 262 K)** and treats 1.80 as the reachable optimum.

---

## 1. Evidence status of every input (read this before trusting any number)

| input | status |
|---|---|
| peak read 911.3 GB/s, 9.5 GB/s at 32 KiB, 774.6 at 1 GiB, launch floor 1.86 µs, D2D 336.6, H2D 14.22, D2H 14.24 GB/s | **measured this box** `run/bench/bwm2-20261109T1228Z.md` — thermal-insensitive (µs kernels, warm-up pinned the clocks) |
| decode 22.044 t/s (llama.cpp, Q2_0, `-ncmoe 10`, q8_0 KV, `-p 0 -n 64 -d 4096`) | **measured, but at 225 W** — above the 100 W / 150 W-≤3-min policy (`NOTES.md:166,179`). `mi50-guard` tripped at 13:39:32 (junction 91 °C vs a 90 °C limit) during one of these runs. **Not a policy-compliant baseline; re-take at 100 W in WS0.** |
| `gfx_act_pct` ≈ 100 with `umc_pct` 3–13 % under load | **measured, but confounded** — see below |
| `t(ms) = 21.85 + 6.32e-5·D` | **fitted** to three depths, unvalidated above 128 K |
| 262 K serves at 32–41 t/s | **measured** `results/benchmarks.md:1043-1052`, `:1086-1090` |
| η ≈ 1.80 | **derived** from the above; the central assumption of the plan |
| the split engine runs on gfx906 | **not established** — this is what WS1/WP2 decide |

**Honest limit on the utilisation evidence.** In `results/flash-20261109-123957-decode-only-4k.csv` there are
24 samples with `busy_pct ≥ 10`. Of those, 10 are low-power transitions (25–36 W, sclk 1 294–1 573 MHz,
`gfx_act` 15–34, `umc` 0–3), and 14 are at 128–184 W with `gfx_act` 99–100 and `umc` 3–13. A published
"every sample was 100 %" claim would be selecting those 14 out of 24, so this plan does not make it. The
defensible statement: **under load, compute activity is 99–100 % while the HBM controller sits at 3–13 %**,
which is consistent with issue-boundedness — and it is *not* a decode-isolated measurement, because
`llama-bench -d 4096` fills the KV cache with prefill before timing, so the loaded window mixes prefill and
decode. WS2 closes that gap with phase-tagged sampling (`--mode server`, `phase` column).

---

## 2. Decisions (topic | decision | why)

| # | topic | decision | why |
|---|---|---|---|
| D1 | engine | **enable and port `src/split/` (fnx) rather than write TP into the main engine** | it already splits every layer with two sums per layer (`src/split/src/model.hpp:1-3`) and its split math is implemented and static-asserted (`card_split.hpp`) |
| D2 | the port's real cost | **replace the WMMA-only paths for gfx906** — expert prompt kernel and attention tiles (`src/hip/mma.h`, `moe_mma.cuh`) — and resolve the `hipStreamWrite/WaitValue32` dependency | `CMakeLists.txt:6-7` states the HIP build uses gfx12 WMMA for exactly those two kernel families; gfx906 has no WMMA. Everything else already goes through the tree's `hip_compat` shim |
| D3 | transport | **keep the host ring; do not add peer access** | `CMakeLists.txt:9-11` forbids peer APIs and `tests/split/test_split_no_peer.py` fails the build if one appears. The budget in §0.4 shows the host ring is sufficient |
| D4 | "bandwidth unlock" | **make the ring fast, not P2P: page-locked buffers, enough outstanding transfers, one ring slot per layer-parity, no synchronous round-trips** | the tax is 3.93 MB/round; at 14.22 GB/s that is 277 µs. The lever is latency and overlap, not raw link rate |
| D5 | P2P / IOMMU | **optional experiment only, behind a build flag, never on the default path** | it is not needed (§0.4) and it is the documented gfx906 crash path. `iommu=pt` therefore stops being a gate for this plan |
| D6 | accuracy | **TP is not bit-exact (summation order changes). Gate on tolerance A2, user-approved (G4)** | the engine's own two-sums design guarantees this structurally |
| D7 | fallback if the port stalls | **channel-parallel TP in the main engine** (§5 WS4): GDN layers are channel-parallel by construction (`ssm_a/alpha/beta/conv1d/dt/norm/out` per channel), QSA layers are textbook + indexer | keeps a second route without the WMMA dependency |
| D8 | KV at 262 K | **`--kv q4_0` or `k8v4`** | 24 576 B/pos fp16 (`index.txt:80,85`: `attn_k`/`attn_v` 2560→512, `is_attn` = `(l+1)%4==0`) ⇒ 6.44 GB at 262 144. q4_0 is **4.5 bits/value** (18 B per 32) ⇒ 6 912 B/pos ⇒ **1.81 GB** |
| D9 | engine choice for the deliverable | **fnx (split) for 2 cards; Strata main engine remains the 1-card path** | the main engine is +22.8 % decode over llama.cpp at 65 535 (`results/benchmarks.md:876-880`: 36.70 vs 29.88 t/s), i.e. **×1.23**, not the "1.86×" revision 1 claimed |

---

## 3. User gates

| gate | what | blocks |
|---|---|---|
| **G1** | purchase/install a second MI50 32 GB; PSU and slot/riser clearance; cooling for ~2× the heat | all 2-card measurement |
| **G2** | power-cap policy for two cards (currently 225 W = `power1_cap_max`; not to be exceeded without approval) | thermal safety during the sweep |
| **G3** | accept a tolerance-based accuracy gate (A2) instead of bit-exact | D6 |
| **G4** | authorise enabling a third-party MIT component in the build (`-DSTRATA_BUILD_SPLIT=ON`, vendored at `third_party/sfnx/`) if that is not already accepted practice here | WS1 |
| — | ~~`iommu=pt` reboot~~ | **no longer required** — P2P is not on the path (D3/D5) |

---

## 4. Mathematics the implementation must respect (corrected)

- Peak read **911.3 GB/s** at 64 MiB/15 360 blocks; 9.5 at 32 KiB; 774.6 at 1 GiB; launch floor **1.861 µs**
  (`bwm2-20261109T1228Z.md`). "72–79 % above 16 MiB" is really **71–79 %** (the 128 MiB row is 0.714).
- Host path **14.22 GB/s each way** (same file) and the engine's own probe printed
  `PCIe probe: 14.2 GB/s host->device (best of 14.2 14.2 14.2 14.2)` — two independent measurements agreeing.
- Per-expert blob: **median 2 073 600 B = 1.978 MiB**, mean **1.952 MiB**, range 1.51–2.18 MB; 48 layers × 256
  experts × blob = **25 146 163 200 B** exactly (`packs/coder_iq1m/native_experts.txt`). Per-token weights =
  1 475 120 640 B dense (`index.txt:3` header) + 480 × mean blob = **2.4574 GB** — the decomposition holds with
  the mean, not with the median (revision 1 used the median and was 2.6 % out).
- KV: 12 attention layers (`is_attn` = `(l+1)%4==0`, `src/split/src/model.hpp:70`) × 2 (K,V) × 512 (2 heads ×
  256) × 2 B = 24 576 B/pos ⇒ 6.44 GB at 262 144; q4_0 (4.5 bit) ⇒ 1.81 GB.
- Split tax and η ≈ 1.80: §0.4.

---

## 5. Work packages

### WS0 — pin the baseline and the corrected numbers (no GPU changes)
- knowledge: `results/benchmarks.md:1040-1056` (the 262 K supersession), `:911-916` (Coder depth rows).
- change: correct `results/roofline-2card-model-2026-11-09.md` and `docs/2x-mi50-60-70-tps-plan.md` so no
  document still presents 10.71 t/s as the 262 K steady state; add the 32–41 t/s rows. **Re-take the single-card
  decode baseline at `power1_cap` = 100 W** (the 22.044 t/s figure was taken at 225 W, above policy) and record it
  with `scripts/bench_record.py` so it lands in `results/runs/` with its full environment snapshot.
- acceptance: **A0** — (a) one grep over `results/ docs/` shows 10.71 only in a "cold-start / superseded"
  context; (b) a policy-compliant 100 W decode row exists in `results/runs/` and is the number every later
  comparison uses.

### WS1 — build the split engine for gfx906 (starts now, no second card needed)
- knowledge: `src/split/CMakeLists.txt:1-80` (arch gate, `STRATA_SPLIT_ARCH 1201`, WMMA notes),
  `src/hip/mma.h`, `src/split/src/moe_mma.cuh`, `src/split/src/{engine.cu,prefill.cu,model.cpp}`,
  `src/split/tools/sfnx.cpp`, and `tests/split/test_split_no_peer.py` (the peer ban).
- change: add gfx906 to the arch gate; provide non-WMMA implementations of the two WMMA kernel families by
  reusing the main engine's wave64 kernels where possible; replace `hipStreamWrite/WaitValue32` with a
  portable wait if ROCm 6.4 lacks stream memory ops on gfx906. Resolve the `card_split.hpp` "CUDA peer"
  comment against the "no peer access" rule so the transport is documented once, correctly.
- tests: `ctest` for the split target; `test_split_no_peer.py` must still pass; a build with
  `FNX_ARCH` forced to the non-WMMA path must not silently select WMMA.
- acceptance: **A1** — `strata-split` links and runs on gfx906 on one card with `ncard=2` emulated (both
  "cards" the same device) producing the **same tokens** as the main engine for a fixed prompt, and
  `test_split_no_peer.py` passes.

### WS2 — correctness and a decode-isolated utilisation measurement
- change: a phase-tagged sampler (`--mode server`, existing `phase` column in the harness) so prefill and
  decode are measured separately; record `gfx_act_pct`/`umc_pct` per phase; and a token-identity test of the
  split engine versus the main engine at `ncard=2` on one device.
- acceptance: **A2a** — token identity on 3 fixtures; **A2b** — separate prefill/decode rows for
  `gfx_act_pct`/`umc_pct`, replacing the confounded evidence in §1.

### WS3 — the two-card measurement and the η verdict (needs G1)
- change: run the acceptance harness (§6) with `ncard=2`: 4 K / 32 K / 128 K / 262 K, `--kv` f16 / int8 /
  q4_0, 3 reps, median, plus a 30-minute sustained arm.
- **decision gate D-η**: if η < 1.5 at 128 K, do not proceed to WS4; the deliverable becomes the measured
  2-card layer-split/capacity result plus WS5.
- acceptance: **A3** — η table across four depths with clocks, stored as evidence.

### WS4 — fallback route: channel-parallel TP in the main engine (only if WS1 cannot be made to work)
- knowledge: the verified layer map — 12 QSA layers at blocks **3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47**
  (with `attn_q/k/v/output`, norms **and an indexer**), 36 GDN layers (fused `attn_qkv`, `attn_gate`, and
  `ssm_a/alpha/beta/conv1d/dt/norm/out`), all 48 also holding `ffn_*_shexp`, the router and `hc_*`.
- change: GDN by channel (state is per channel — Mamba-style, no sequence-parallel scan; one collective at
  `ssm_out`); QSA by column/row split **plus an explicit indexer decision and an indexer-selection equality
  test**; `comm::allreduce_f32` extracted from `src/dsv41/ds4_kernels.cu:2709` (note: its reduce-scatter path
  is used only for `a.nm > 2`, `:2711`, so a 2-card run takes the 2-member path).
- acceptance: **A4** — 4 K decode ×1.15 vs the 1-card baseline with identical indexer selection.

### WS5 — the instruction-side mitigations (independent of cards; run in parallel)
- knowledge: the measured 3–13 % `umc_pct`; the repack table (Q8_0 +12…+41 %, IQ4_NL +5 % gen, Q5_1 +84 %/+74 %,
  Q6_K +69 %/+59 %, Q3_K and IQ3_XXS not repacked).
- change: because bytes are cheap here, A/B a higher-bit-rate, cheaper-to-unpack format against IQ1_M at equal
  VRAM; enable fused gate/up and the MoE matvec fusion.
- acceptance: **A5** — ≥1 arm ≥ baseline decode with PPL inside the G3 tolerance.

### WS6 — optional P2P study (explicitly off the critical path)
- change: a standalone `run/bench/p2p.hip` probe (peer capability, copy ladder, one-way write latency) to be
  run only if WS3 shows the host ring is the limit. It must not appear inside `src/split/`.
- acceptance: **A6** — a decision, with numbers, on whether peer writes would beat 14.22 GB/s host staging.

---

## 6. Acceptance criteria

| id | criterion |
|---|---|
| A0 | no document presents 10.71 t/s as 262 K steady state |
| A1 | split engine builds and runs on gfx906, one card, `ncard=2` emulation, identical tokens, peer ban intact |
| A2a | token identity vs main engine on 3 fixtures |
| A2b | decode-isolated `gfx_act_pct`/`umc_pct` rows |
| A3 | η measured at 4 depths; **D-η gate** |
| A4 | fallback route: 4 K ×1.15 with identical indexer selection |
| A5 | ≥1 instruction-side arm ≥ baseline, PPL in tolerance |
| **A7** | **262 K decode ≥ 61 t/s (η ≥ 1.70) on 2 cards; 4 K ≥ 80** |
| A8 | 30-minute sustained: no junction > 90 °C, mclk stays 1 000, first-vs-last-minute loss < 5 % |
| A9 | accuracy inside the G3 tolerance: PPL within +2 % of the 1-card arm; 3-turn fixture answer fields match |

---

## 7. Risks

| # | risk | likelihood | mitigation |
|---|---|---|---|
| R1 | the WMMA-only kernel families have no cheap gfx906 substitute and the port becomes a rewrite | medium | WS1 is a build+corners job that can start today on one card; WS4 is an independent fallback that needs no WMMA |
| R2 | η < 1.5 even when the engine runs, because 96 host-ring round-trips per round dominate | medium | the D-η gate at WS3 stops the plan before WS4; the host-ring budget (§0.4) predicts 277 µs + latency, which is testable in WS2 without a second card (two rings on one device) |
| R3 | the `card_split.hpp` "CUDA peer" comment means the HIP path *does* expect peer writes, contradicting the CMake rule | medium | WS1 resolves it explicitly; if peer writes are required, D3 flips and G4 (`iommu=pt`) returns as a gate |
| R4 | accuracy shift from changed summation order | certain | A9 tolerance; keep a 1-card arm in every comparison |
| R5 | thermal/power with two 225 W cards in this case | medium | G2 + WS0/WS3 gating on 2-card thermals; `mi50-fan-curve` and `it8686 fan5` are the levers |
| R6 | one writer per file collisions | low | WS1 owns `src/split/**`, WS4 would own `src/comm/**` + the qwen4exp shard sites, WS5 owns quant/flag arms only, the harness owner owns `scripts/two-card-accept.py` |

---

## 8. Execution order

```
WS0 ─┬─► WS1 ─► WS2 ─┬─► WS3 (needs G1) ══(D-η)══► accept A7
     └─► WS5 ────────┘        │
                              └─ fail ─► WS4 ─► accept A4, report ceiling
WS6 only if WS3 blames the ring.
```

---

## 9. What revision 2 changed, and why

| # | revision 1 said | truth | consequence |
|---|---|---|---|
| 1 | "Strata has no tensor split; write it" | `src/split/` **is** a tensor-parallel Flash-Next engine (`src/split/src/model.hpp:1-3`), vendored from sFNX, MIT | the plan becomes a port, not a design |
| 2 | P2P/`iommu=pt` is a prerequisite ("bandwidth unlock") | the engine forbids peer access by rule and test (`CMakeLists.txt:9-11`) | `iommu=pt` drops from a gate to an optional study (WS6) |
| 3 | 262 K collapses to 10.71 t/s from a capacity cliff; 2 cards give a "4× rescue" | 10.71 is a cold-start row; steady state is **32–41 t/s** (`benchmarks.md:1040-1056`) | the target is ×1.67–1.94 of a healthy baseline, not a rescue |
| 4 | η ≤ 1.94, target 1.85 | recomputed η = 21.85/(21.85/2 + 1.28) = **1.80** | A7 set at η ≥ 1.70 (61 t/s) |
| 5 | "72–79 % above 16 MiB" | 71–79 % (128 MiB row = 0.714) | cosmetic |
| 6 | per-expert "2.08 MiB median" | median **1.978 MiB** (2 073 600 B), mean 1.952 MiB; the 2.457 GB decomposition holds only with the mean | numbers corrected |
| 7 | q4_0 KV = 1.61 GB | q4_0 is 4.5 bits/value ⇒ 6 912 B/pos ⇒ **1.81 GB** | corrected |
| 8 | "collective volume 3.84 MB" | 96 × 40 KiB = **3 932 160 B ≈ 3.93 MB**; 277 µs at 14.22 GB/s | corrected |
| 9 | Strata is "1.86× faster than llama.cpp" | 36.70/29.88 = **×1.23** (+22.8 %) | corrected |
| 10 | decode utilisation evidence "every loaded sample 100 %" | 14 of 24 loaded samples are 100 %; 10 are low-power transitions; the window mixes prefill and decode | the claim is now stated as "under load: 99–100 % / 3–13 %", with WS2 closing the decode-isolation gap |
| 11 | "GDN is the hard part; may need a sequence-parallel scan" | §4 layer map: GDN state is per channel, so the split is Mamba-style channel-parallel | risk downgraded; WS4 keeps replication as the safe arm |

---

## 10. Clean end state

- `strata-split` builds and runs on gfx906 with `ncard=2`, is off by default, and changes no existing path.
- Every number in `results/` from this plan is reproducible with `scripts/two-card-accept.py` and
  `run/bench/bwm2.hip` in one command.
- `results/roofline-2card-model-2026-11-09.md` carries the measured η, replacing its `[INFERENCE]` tags.
- If WS3 fails the D-η gate, this document records the measured stopping point and the plan ends at WS5's
  instruction-side results rather than leaving an open promise.
