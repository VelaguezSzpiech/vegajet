# VegaJet — Executive Summary (one page)

## What VegaJet is today (v0.1.2, measured)
A ROCm-free inference engine for AMD's retired **gfx906** GPUs (MI50/MI60 family). It talks directly to the Linux `/dev/kfd` driver. On **3× MI50 32 GB** running the **122B Ornith MoE**:
- **175.6 tok/s** single-stream decode (≈ 3.8× llama.cpp)
- **412–418 tok/s** lossless speculative decode (on repeated-code workloads)
- **213.7 tok/s** with 4 concurrent streams, 129/129 bit-exact parity, 0 ECC errors, 0 B register spill

## What the Milky Way plan proposes
1. **Clean up** the repo, legal setup and kernel-driver safety (week 1).
2. **Make it universal:** any gfx906 card, any model, no ROCm install (weeks 2–6).
3. **Moonshots:** XGMI bridges, persistent megakernels, better speculation, 552B models, multi-node clusters (months 2–4).
4. **Beyond chat:** RL rollouts, image diffusion, FP64 science, speech, vector search (months 4–9).

## Audit in five lines
- ✅ The measured numbers and nearly all the arithmetic are correct.
- ⚠️ It's about **3–4× too much work** for 9 months.
- ❌ Three projections are wrong or overstated: **Flux 2.42 s/it** (would need 97% of peak), **8-card "1,000 tok/s"** (two hives still talk over PCIe), **25–35% pruning as the default** (conflicts with a 98% quality target).
- ❓ The 2026 papers and the "ROCm 10.0" citation need checking. Clean up the citation padding and the `[span_..]` export corruption.
- 🕳️ Missing: a **quality harness**, a **model advisor**, a **UI**, **Windows**, a **docking API + licence boundary**. Those are your additions.

## The plan: Roadmap v3.1, critical-path sprint
Five AI plans (Claude 5x, Codex 5x, Gemini Pro ×2, OpenCode Go) run as **one conductor + six workers** pulling from a git task board. See `03_ROADMAP_v3_SPRINT.md` and `04_HARNESS_RUNBOOK.md`.

| Tag | Date | Ship |
|---|---|---|
| `v0.1.3` | **Dec 2** | Clean: hygiene, hardening, CI, golden references |
| `v0.2.0` | **Dec 11** | **Your features:** AutoPack · AutoCut · any-model IR · all gfx906 (+ MI100 code) · advisor · UI · installer/setup · Windows client · docking API |
| `v0.3.0` | **Dec 18** | Everything else, code-complete |
| `v1.0-rc` | **Dec 21** | 552B capacity mode, platform + SDK freeze |

The floor is set by a 58 agent-hour critical path (contracts → IR → AutoCut) and by rig hours, not by the number of agents. A second test box (~$500) is the cheapest way to buy slack.

## The one insight to remember
When a model spills into system RAM, **RAM bandwidth decides whether you can keep 90% of the speed, not how much you prune.** A desktop with dual-channel DDR4 (~40 GB/s) can't hold 90% on a 235B model with 3 cards. An 8-channel server (~150 GB/s) holds 94% without pruning anything. AutoCut should say this to users plainly instead of overpromising.
