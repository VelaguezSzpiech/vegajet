# VegaJet Masterplan — Audit

**Audited document:** "VegaJet v0.1.2 Live Audit and the Milky Way Masterplan" (state as of 2026-11-29 23:29 CET)
**Audit date:** 2026-11-30
**Method:** I recomputed the arithmetic, checked hardware claims against published AMD specs I know, and checked that the plan is consistent with itself. I modelled your new asks with `tools/vegajet_plan.py`. I could not see the repo, the `3x mi50/` logs or the 2026 papers, so anything that depends on them is marked **unverified**.

---

## Verdict

**The engineering core is strong and the measured numbers hold up. The plan is about 3–4× too big for its timeline. It mixes modelled projections in with measured results, a few projections are physically wrong, and it leaves out the five things that most decide adoption:** a quality-evaluation harness, model discovery, a UI, Windows, and a stable API/licence boundary that lets other projects build on VegaJet.

| Area | Grade | One-line reason |
|---|---|---|
| Measured results (v0.1.0 → v0.1.2) | **A** | Internally consistent; the arithmetic reproduces exactly |
| Pillar 1 — hygiene / KFD hardening | **A−** | Concrete and correctly first. Missing: an HTTP auth/security item |
| Pillar 2 — universal plug-and-play | **B+** | Right direction. "Weeks 2–6" for IR + VM + 4 families + 5 SKUs + packaging is too much |
| Pillar 3 — moonshots | **C+** | Physics mostly sound, but the 8× "dual-hive" topology and the 1,000 tok/s headline are overstated |
| Pillar 4 — beyond chat | **C** | The Flux projection needs 97% of peak INT8. The HPC pitch skips how OpenFOAM/GROMACS would actually call VegaJet |
| Sourcing and presentation | **C−** | Citation padding, export corruption, unverified 2026 references |

---

## 1. What checks out (measured or arithmetically verified)

| Claim | Check | Result |
|---|---|---|
| 96 AllReduces × 11.78 µs = 1.131 ms/tok | 96 × 11.78 = 1,130.9 µs | ✅ |
| AR share of decode = 19.9% | 1.131 / 5.695 | ✅ 19.86% |
| XGMI cut to ~2.5 µs → 208.2 tok/s | 5.695 − 96 × (11.78 − 2.5)/1000 = 4.804 ms | ✅ 208.2 |
| Asymmetric sharding gain +5.73% | 2,363 / 2,235 | ✅ 5.73% |
| 552B @ 3.25 bpw = 224.2 GB | 552e9 × 3.25 / 8 | ✅ 224.25 GB |
| 16B active @ 3.25 bpw = 6.5 GB/tok | 16e9 × 3.25 / 8 | ✅ |
| GRPO prompts/hr: 7.6 / 35.2 / 68.4 / 107.1, "14×" | 16,384 tok ÷ rate ÷ 0.75 | ✅ all four; 107.1/7.58 = 14.1× |
| FP64 $/TFLOPS ≈ $41 | $275 / 6.7 | ✅ (≈ $42 using AMD's official 6.6 TFLOPS) |
| ANN: 36M × 768 int8 ≈ 28 GB, 33 ms @ 850 GB/s | 27.6 GB / 850 GB/s | ✅ 32.5 ms |
| My planner calibration: Ornith Q4 on 3× MI50 | 5.63 GB/(2,370 × 0.85) + 1.131 + 48 × 0.037 ms | ✅ reproduces 175 tok/s |

## 2. Errors and overstated claims (fix before publishing)

1. **The Flux.1-dev projection is not physically credible.** 125.5 TFLOP/step ÷ 2.42 s = **51.9 TOPS sustained, which is 97% of the MI50's 53.6 TOPS INT8 peak.** No real GEMM+attention pipeline sustains that. At a realistic 50–65% you get **~3.6–4.7 s/it on 1× MI50**. That is still about 1.6–2× better than the 7.41 s/it ROCm baseline. Publish that number instead.
2. **"8× MI50 dual-hive → 1,000 tok/s" hides a topology problem.** An MI50/MI60 XGMI hive tops out at **4 cards**. Eight cards are two hives joined over **PCIe**, so any 8-way tensor-parallel AllReduce still crosses PCIe. Per-card work also halves while fixed per-layer overheads stay the same. Use **TP=4 × 2 replicas** (throughput) or **TP=4 × PP=2** (capacity), and label 1,000 tok/s as *aggregate, Hybrid-spec, repeated-code workload*.
3. **The 25–35% RAZOR default contradicts the 98%-quality target you now want.** Q4 quantization alone already costs ~1–1.5%, which leaves room for only about **10–15% expert pruning** under a 98% floor. The planner run confirms this. Make 25–35% an explicit "capacity mode", not the default.
4. **Activation-shipping ignores per-layer round-trip latency.** Each layer with a cold expert needs a GPU→CPU→GPU sync (~10–20 µs). At 48–94 layers this costs 0.5–1.4 ms/tok if misses are common, which is as large as the whole AllReduce tax. The ~199 tok/s EPYC figure leaves it out. (`vegajet_plan.py` includes it.)
5. **The Radeon Pro VII ECC column says "Off".** AMD markets the Pro VII with ECC HBM2 support, so check this. If it is supported, keep the RAS monitor on for Pro VII.
6. **XGMI bandwidth.** AMD quotes MI50/MI60 as "up to 184 GB/s peer-to-peer" in a 4-GPU hive, not "2 × 100 GB/s". Use AMD's wording.
7. **Hardware cost.** "4× MI50 hive $800–1,400" leaves out the XGMI bridge (rare, often more expensive than a card) and the server chassis that can physically take one. Quote bridge + chassis separately.
8. **The FP64 "serves OpenFOAM / GROMACS / LAMMPS" claim has no integration path.** Those codes call HIP/SYCL/Kokkos or BLAS/FFT APIs, not a custom library. Without a BLAS/FFTW-compatible shim (or upstream backend work), `vegajet-hpc` serves people who write their own code, not existing applications.

## 3. Unverified (verify before citing publicly)

* **2026 references:** MonoMoE (arXiv:2609.04244), DeepSeek-V4.1-Flash (2609.19969), RAZOR (2609.30465), AcceptMoE (2608.02989), SlimSpec (2605.10453), D-Loop, GLM-5.x, Qwen3.8. These postdate my knowledge and I could not open them. Check each ID, its title and the specific numbers quoted.
* **"ROCm 10.0 changelog removed MI50/MI60."** ROCm 7.0 shipped in September 2025. A jump to 10.0 by late 2026 would be unusual, so check the version number. The underlying point (gfx906 is out of support) is right either way.
* **DeepSeek-V4.1-Flash "8B active in prefill, 16B in decode".** Decode activating *more* than prefill is unusual. Confirm this before sizing `VJQ3`/Engram work around it.
* **Linux 7.0 amdgpu parameter hazards** (`vm_block_size=11`, `vm_size=2048`). Reproduce them on a 7.0 kernel before `vegajet doctor` flags them.
* **"Radeon Pro V420 never released."** This is plausible. Drop it either way, since nobody can buy one.

## 4. Presentation defects

* **Citation padding.** Blocks like `[1][2][3][4][5][6][7][8]` are attached to claims those sources do not support (for example, a Reddit thread cited for A100 FP64 pricing). Cite one source per claim, or none.
* **Export corruption.** Eight `[span_NN](start_span)[span_NN](end_span)` fragments split words (`VJ_I…Q`, `/sys/class/kf…d`, `.hi…p`, `N=1.….8`). Clean them before this goes anywhere public.
* **Measured and modelled numbers sit side by side** in the same tables. Mark every modelled figure (for example with *italics* or "~model").
* **Speed claims need their workload.** 412–418 tok/s is Hybrid spec on repeated code. State the workload next to it.

## 5. Strategic gaps

| Gap | Why it matters | Where it lands in Roadmap v2 |
|---|---|---|
| **No quality-evaluation harness** | Parity and KLD prove correctness, not "98% of the model's intelligence". Pruning and new quants can't be shipped safely without one | `vj-eval`, Week 2 (gates AutoCut) |
| **No "what can I run?" advisor** | The first question every new MI50 owner asks | `vegajet fit` / Advisor, Weeks 1–3 |
| **No UI** | Limits the audience to CLI users | Web UI, Weeks 3–5 |
| **No Windows story** | About half of hobbyists. Hard blocker: no `/dev/kfd`, and Instinct cards have no Windows driver | Three-path plan, see `specs/UI_AND_WINDOWS.md` |
| **No stable embedding API/ABI** | "Others dock their projects onto VegaJet" needs a contract | Docking SDK, v0.2 |
| **AGPL vs "docking"** | AGPL-3.0-only covers anything that links `libvegajet`. Many projects can't accept that | Licence the SDK/ABI layer (or define the network-API boundary) explicitly; see `specs/DOCKING_SDK.md` |
| **CLA vs DCO** | A CLA signals possible relicensing and puts contributors off | Use a DCO unless dual-licensing is actually planned |
| **HTTP server security** | Agents and swarms will expose `/v1/*` on LANs | API keys + bind-localhost default in v0.1.3 |

## 6. Your new asks, audited

| Your ask | Your window | Feasible as asked? | Recommended |
|---|---|---|---|
| Ultra-efficient quant packaging for any MI50 combination | ≤ 1 week | **Yes, for v1**, if scoped to a planner + `.vjpack` cache over the existing formats | AutoPack v1 by **Dec 14** (VJQ3/VJQ2 later) |
| Automatic, dynamic RAZOR-style expert cutting + RAM offload at ≥90% speed / ≥98% quality, all models, all rigs | same week | **No.** It needs `vj-eval`, offline expert scoring per model and the universal IR first. Physics also says **≥90% is unreachable on dual-channel desktop RAM for models much larger than VRAM** (see §7) | Preview for Qwen3-MoE/Ornith family **Dec 22–Jan 4**; general in **v0.2 (late Jan)** |
| MI60, Radeon Pro VII, Radeon VII | same window | **Yes.** Same gfx906 ISA, profile work only | **Weeks 2–3** |
| MI100 | same window | **No.** gfx908 is a different ISA (MFMA matrix cores, AGPRs). Recompile + reverify gets parity; MFMA kernels give the real win | **v0.3, Feb–Mar** |
| "Older Radeon" (MI25, Vega 56/64) | same window | **No.** gfx900 has no `v_dot4`/`v_dot8`, so every quant kernel needs a fallback | Best-effort / community, **after v0.3** |
| Polaris (RX 480/580, MI6/MI8) | — | **Not worth it** (8 GB, weak KFD, no packed math) | Out of scope, said publicly |
| Plug-and-play for any model | — | Needs the universal IR | **v0.2** |
| Model advisor with frequently updated data | — | **Yes.** Prototype already exists. Refresh the catalog daily (hourly gains nothing; benchmarks don't move hourly) | `vegajet fit` **Week 1**, live catalog **Week 3** |
| GUI | — | Yes | Web UI MVP **Weeks 3–5** |
| Windows | — | **Not natively for MI50 in this window.** See the three-path plan | Client **Week 4**, Live-USB appliance **Feb**, Vulkan backend for Radeon VII/Pro VII **research Q1** |
| RL / fine-tuning | after majors | Agreed | After v1.0 |

## 7. The key physics finding for AutoCut (from `tools/vegajet_plan.py`)

When a model spills into host RAM, **host-RAM bandwidth, not the pruning percentage, decides whether ≥90% speed is possible.** For the "≥90% speed" constraint to hold, cold-expert reads have to finish while the GPUs are working:

```
miss_rate × routed_active_bytes / RAM_BW  ≤  active_bytes / (GPU_BW × 0.85)
```

| Scenario (Qwen3-235B-A22B, 98% quality floor) | Plan | Predicted speed |
|---|---|---|
| 3× MI50 32 GB + dual-channel DDR4 (~40 GB/s) | Q4, prune 10%, 32 GB in RAM, 6.1% cold hits | **54 tok/s = 64% ✗** |
| 3× MI50 32 GB + 8-channel EPYC (~150 GB/s) | Q4, prune 0%, 44 GB in RAM | **79 tok/s = 94% ✓** |
| 4× MI50 32 GB + dual-channel DDR4 | Q5, prune 15%, 20 GB in RAM | **82 tok/s = 90% ✓** |

**What this means for the product:** AutoCut can't promise 90/98 on every rig. It should **always state which target it can't meet and why** (for example "add one card or move to 8-channel RAM"). That honesty is itself a feature no other engine offers. All quality figures stay placeholders until `vj-eval` measures each model.
