# VegaJet Roadmap v2 — "Dock Anything, Run Anywhere"

**Supersedes:** Milky Way Masterplan release trains (v0.1.3 → v1.0).
**Starts:** Monday 2026-12-01.
**North star:** a well-built engine that people can **dock their own open-source projects onto**. It should work on **any mix of supported AMD cards**, run **any modern model** without per-model code, and **tell you what to run**.

### What changed vs. the Milky Way plan

1. **Your additions move to the front:** AutoPack, AutoCut, the gfx906 family, the model advisor, the UI and Windows. XGMI, MonoMoE and 552B shift back by about 6–8 weeks.
2. **A quality harness (`vj-eval`) becomes a gate.** Nothing that prunes or downcasts ships without measured quality.
3. **Docking is a product:** a stable REST + C ABI + plugin hooks, with an explicit licence boundary.
4. **Beyond-chat work (RL, QLoRA, DiT, HPC) moves after v1.0**, as you asked.

---

## Timeline at a glance

| Train | Dates | Theme | Headline deliverables | Exit gate |
|---|---|---|---|---|
| **v0.1.3** | Dec 1 – Dec 7 | Hygiene + "What can I run?" | Pillar 1 sweep (branches, AGPL release, CI green, T-25 power fix, AQL deadlock patch, ELF spill assert, `doctor` for Linux 7.0); **`vegajet fit`** (from `tools/vegajet_plan.py`); HTTP API keys + localhost default; DCO | CI green on all refs; `privacy_audit.sh` 0 hits; `fit` output reproduces measured 175.6 tok/s ±3% |
| **v0.1.4** | Dec 8 – Dec 14 | **AutoPack v1** | Load-time pack planner for any N=1..4 mix of MI50 16/32 + MI60; BW-proportional sharding default-ON; **`.vjpack`** on-disk cache (second load = mmap + DMA); **`vj-eval` v1** (KLD + 6-task mini suite) | Ornith-122B: ≥175 tok/s, 129/129 parity; 2× MI50-16 rig serves a 30B MoE; cold start ≤ 60 s from `.vjpack` |
| **v0.1.5** | Dec 15 – Jan 4 *(holiday-aware)* | Family + AutoCut preview + UI | gfx906 family profiles (MI50-16, MI60, Radeon Pro VII, Radeon VII); USERPTR fallback without ReBAR; **AutoCut preview** (Ornith / Qwen3-MoE family); **Web UI MVP**; **Model Advisor** with daily signed catalog; **Windows client** (UI + advisor talking to a Linux node) | Every gfx906 SKU passes parity on ≥1 model; AutoCut reports measured `vj-eval` ≥98% or refuses; UI usable without CLI |
| **v0.2.0** | Jan 5 – Feb 1 | **Universal plug-and-play** | Universal Micro-IR + Fusion PassManager + 2-block bytecode VM; **AutoCut general** (all MoE families via IR); **Docking SDK v1** (REST/OpenAI/Anthropic + C ABI + plugin hooks, semver-frozen); zero-ROCm AppImage / .deb / OCI; N=1..8 discovery | 4 families, zero model-specific `.hip`; no regression vs v0.1.4; install → serve < 60 s on stock Linux |
| **v0.3.0** | Feb 2 – Mar 29 | Wider silicon + speed | **MI100 (gfx908) backend** (parity first, then MFMA prefill); **VegaJet Live USB** (Windows users boot it); XGMI transport; VJQ3/VJQ2 zero-LUT formats; SuffixDecoding default-ON; **AutoCut v2** (runtime hot-expert LRU residency) | MI100 parity + ≥ MI50 tok/s; XGMI 3× MI50 > 205 tok/s raw |
| **v0.4.0** | Apr – May 2027 | Frontier scale | MonoMoE megakernels; PP over 10GbE / RoCEv2; 552B-class MoE on 4–8 cards; disaggregated prefill + radix cache; **Windows Vulkan backend beta** (Radeon VII / Pro VII); gfx900 fallback kernels (community) | 552B-class interactive (≥ 20 tok/s) on 8× MI50; Windows native beta on Radeon VII |
| **v1.0.0** | Jun – Aug 2027 | The platform | `libvegajet-kfd` extracted; plugin registry; ABI stability promise; docs site; reproducible builds | 3 external projects docked in production |
| **post-1.0** | H2 2027 | Beyond chat | `vegajet-rollout` (GRPO), QLoRA trainer, `vegajet-dit`, `vegajet-hpc` (+ BLAS/FFTW shim), audio, vector search | Per Milky Way Pillar 4, with corrected targets (see Audit §2) |

---

## Your ask vs. this schedule

| You asked | You wanted | Scheduled | Why the difference |
|---|---|---|---|
| Quant packaging for any MI50 combo | ≤ 1 week | **Dec 14 (2 weeks)** | Week 1 is the hygiene sweep. Packing on a red CI is how regressions hide |
| Automatic RAZOR expert cutting + RAM offload, 90% speed / 98% quality, every model & rig | ~1–2 weeks | **Preview Jan 4, general Feb 1** | It needs `vj-eval` (to prove 98%), per-model router statistics, and the universal IR to reach "every model" |
| MI60 / Pro VII / Radeon VII | ~1–2 weeks | **Jan 4** | Same ISA. Mostly profiles and qualification time on real cards |
| MI100 | ~1–2 weeks | **Mar 29** | New ISA (gfx908). Every `.hsaco` must be rebuilt and reverified |
| Older Radeon (Vega 56/64, MI25) | ~1–2 weeks | **v0.4, community** | No dot-product instructions on gfx900, so new kernels are needed |
| Model advisor | — | **Dec 7** (CLI) / **Jan 4** (live catalog) | The prototype already exists |
| UI | — | **Jan 4** | — |
| Windows | — | **Client Jan 4 · Live USB Mar · native beta May** | No `/dev/kfd` on Windows; Instinct cards ship no Windows driver |
| RL / fine-tuning | after majors | **post-1.0** | As you asked |

## Standing gates (every tag)

0 B private spill · bit-exact parity on the reference set · 0 UE / 0 DE across 6 RAS blocks · `privacy_audit.sh` exit 0 · **new:** `vj-eval` delta published for any default that changes weights · **new:** `fit` prediction within ±10% of measured tok/s on the qualification rigs.

## Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Single maintainer + agents can't sustain this pace | High | Hard scope cuts: anything not in the exit gate slips, not the date. Recruit gfx906 testers through Discussions in Week 1 |
| AutoCut quality worse than placeholder curves | Medium | Ships as preview; refuses plans below measured floor; capacity mode is opt-in |
| No MI60 / Pro VII / Radeon VII / MI100 hardware on hand | High | Community qualification program: `vegajet doctor --report` → opt-in upload; buy one MI100 (~$500–900 used) |
| Windows native path blocked by drivers | High | Client + Live USB give Windows users a working path without it |
| Unverified 2026 papers turn out wrong | Medium | Verify before building on them (Audit §3) |
| AGPL deters docking projects | Medium | Licence decision in Week 1 (see `specs/DOCKING_SDK.md`) |
