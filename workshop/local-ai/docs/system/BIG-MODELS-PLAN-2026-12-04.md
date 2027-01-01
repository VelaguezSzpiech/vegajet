# Big local models — plan for a NEW session (decided 2026-12-04, not started)

Context: 3× MI50 = 96 GiB VRAM (HBM ~750–840 GB/s per card, measured with `vegajet doctor --bench`), host RAM
62 GiB DDR4 at **64–67 GB/s read** (measured `membw.c`, 12–24 threads), PCIe Gen3 (45 = x8). Storage layout and
placement rules: `/etc/workstation/STORAGE.md`. Models go to `/srv/ai/work` → verify sha256 → `/srv/ai/models`.

## Principle (from the measured bandwidths)
RAM is ~13× slower than HBM, so every GB of weights read per token from RAM costs ~13× a GPU GB; ~12 % of experts
in RAM roughly halves decode (arithmetic, to be confirmed by the offload benchmark below). Therefore each model
gets two profiles:
- **FAST** (default): smartest quant that fits 100 % in VRAM with KV + drafter; speculative decoding on.
- **SMART** (optional): bigger quant, least-used experts in RAM; slower, for hard tasks.
RAM/SSD is used for data read sparsely per token: Engram / n-gram tables (Hy4, DeepSeek V4.1, Qwen4 PLE), the
vision encoder, long-context KV overflow.

## Per model
| Model | FAST profile | SMART profile | Drafter | Download |
|---|---|---|---|---|
| Ling 3.2-air (128B, hybrid-linear) | bartowski **Q4_K_M 80.4 GB** (have Q3_K_M 61.5 GB) | Q6_K 111.4 GB (~19 GB RAM) | none known; check model card for MTP | 80 GB ≈ 1.4 h |
| Hy4 Flash (220B, 11.3B active, Engram 63.5B) | Tencent quant with trunk ≤ ~85 GB (Q3_K? sizes hidden: repo gated → owner must accept license + `hf auth login`); Engram table on host (have AtomicChat Q4_0 table 35.6 GB, "[quote removed]" per their README) | Tencent Q4_K_M trunk 105 GB (+13 GB RAM), top-1 89.3 % vs 76.4 % for current AD-IQ2 | **DFly2** `AngelSlim/Hy4-flash-DFly2-B6` (0.85B, reuses target sparse KV + top-k) | ~85–105 GB |
| DeepSeek V4.1 Flash | have `DeepSeek-V4.1-Flash-Engram-IQ4_NL` 103 GiB (`/srv/ai/models/deepseek/...`); first verify its trunk vs Engram split, put Engram on host | — | **DFly2** `AngelSlim/DS-V4.1-Flash-DFly2-B6`; dspark Q8_0 draft already on disk | drafter only |
| ERNIE 5.5 Flash (280B, 14B active) | only IQ2_XXS 82.8 GB fits VRAM (84 % chat top-1) — weak | **Xylolabs IQ3_XXS 127.2 GB** (92.6 % chat top-1, ~35 GB RAM) — recommended; ERNIE is a SMART-profile model | DSpark sidecar (aiohow, 43 GB f16 — too big; look for a quantised one) | 127 GB ≈ 2.2 h |

Needs llama.cpp builds: ERNIE = PR #31925 (commit 7d9d5c35); Hy4 = the Hy4 PR used by AtomicChat; Ling = master.

## DFly2 (Tencent AngelSpec, 2026-11-26, Apache-2.0)
- Weights exist for **Hy4 Flash, DeepSeek-V4.1-Flash, GLM-5.3-Flash** only. It needs a sparse-attention target
  (shares KV cache + indexer top-k), so it cannot attach to Ling (hybrid-linear) or ERNIE as-is. Qwen4 has sparse
  attention (QSA indexer) and could get a DFly2 trained with AngelSpec — a training project, not a download.
- Tencent's numbers (H20, vLLM, concurrency 1): Hy4 Flash agentic 3.41× decode, 1.67× end-to-end. Not measured here.
- **Our llama.cpp has no `dfly` spec type** (it has mtp, dflash, dflash2, dspark, eagle3, ngram…). Running DFly2 on
  the MI50s requires a port (llama.cpp or VegaJet) — highest-value engine task for Hy4 + DeepSeek.

## Native VegaJet support (owner requirement, 2026-12-04)
Every model above must eventually run on **VegaJet natively**, not only on llama.cpp. Today none of them can:
VegaJet's automatic GGUF lowering (`ir/lower/gguf_adapter.cpp`) accepts only `llama`, `qwen2`, `qwen3moe`,
`gpt-oss`; each of these models adds operations that need a hand port (procedure: `vegajet-model-port` skill —
CPU reference → token parity 129/129 vs llama.cpp → gfx906 kernels → Mode A/B benches vs the llama.cpp baseline).
llama.cpp stays the bring-up engine and the parity oracle until each port passes.

| Model | New ops VegaJet must add (beyond Ornith's GDN/MoE/attention) | Order |
|---|---|---|
| **Qwen4-35B-A3B** (in progress, branch `feat/qwen4exp-native`) | 4-stream hyper-connections, QSA sparse attention + indexer, PLE/Engram n-gram table (host RAM), IMRoPE, MTP head | 1 — template for the rest |
| **DeepSeek V4.1 Flash** | DSV4 hyper-connections (shared with Qwen4), MLA + lightning indexer sparse attention, Engram table, MTP; DFly2 drafter | 2 — reuses Qwen4's HC + Engram work |
| **Hy4 Flash** | Engram (63.5B table in RAM), sparse attention shared with DFly2, Hy4 MoE routing | 3 — DFly2 port is shared with DeepSeek |
| **Ling 3.2-air** | hybrid linear attention (Lightning-style) + MoE; closest to Ornith | 4 — likely smallest port |
| **ERNIE 5.5 Flash** | ERNIE MoE + attention variant; SMART profile = RAM-offloaded experts, needs VegaJet expert offload | 5 — needs the offload path first |

Shared building blocks to build once: hyper-connection mixer kernels, host-RAM n-gram/Engram gather (pinned,
read sparsely per token), sparse-attention block selection, MTP/DFly2 draft path, expert offload to RAM.
Exit criterion per model: VegaJet parity 129/129 and faster than the recorded llama.cpp number on the same rig.

## First steps in the new session
1. Offload penalty benchmark on this rig (Ling Q3_K_M, already on disk): 100 % GPU vs 10/20/30 % experts on CPU
   (`-ot`), with/without drafter → real speed curve before any big download.
2. Owner: accept Tencent Hy4 license, `hf auth login`. Then list Tencent quant sizes, pick FAST/SMART.
3. Queue downloads overnight with the verified parallel fetcher (all files at once, ~14 MB/s line cap).
4. Build per-model llama.cpp variants in `/srv/dev-bulk/builds/`, register models in `/srv/ai/models` + catalog.
5. Plan the DFly2 port.
