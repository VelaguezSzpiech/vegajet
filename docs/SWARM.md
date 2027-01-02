# VegaJet 4-Tier Local Swarm Architecture (3× MI50 `gfx906`)

VegaJet's local swarm stack (`tools/swarm/`, exposed via `vegajet-run router --swarm`, `vegajet-run swarm`, `vegajet-run delegate`, and `~/.local/bin/{swarm,swarm-router,swarm-delegate,hy41-delegate,nano-delegate,qwen4-delegate,ds41-delegate}`) orchestrates all four flagship local engines with **less harness, more model**:

- **Unrestricted `reasoning_effort="max"` by default** across all tiers (`max_tokens >= 16384`), live-changeable per request (`max | high | medium | low | off` + optional `thinking_budget`) via `--effort`, HTTP header `X-Swarm-Effort`, or Pi `/effort <level>` with **zero server restart**.
- **Sticky-first wave router (`127.0.0.1:8150/v1`)** calibrated to measured NVMe-to-HBM2 reload times so multi-model swaps never thrash (`<= 10%` swap tax).
- **Clean-room isolation & executable gates:** `fanout` (ephemeral `git worktree` + shared `sccache` via `SCCACHE_BASEDIRS`, auto-pruned), `relay` (wiping scratch scripts and failed transcripts between legs), and `escalate` (batch-deferred handoff of minimal failing reproducers).

## 4-Tier Engine Matrix & Reload-Calibrated MEWD Floors

| Tier | Model & Port | Live Engine & Power | Active Cap | Measured Reload / MEWD | Best Role |
|---|---|---|---:|---:|---|
| **Tier 1** | **HY4.1 Flash** (`:8100`, `hy4.1-flash`) | `hy41-brakefix-v3` (1×1M solo) / `hy41-multi-v1` (`hy41-c2`/`c3`/`c4`, `175 W`, Q5 + prefix RAM) | `1–4` | `55.1 s` / **8 min (`480 s`)** | Fastest cold start, 1M solo or C=2/3/4 parallel coding (`77/65/57` plain, `90/70` suffix), `--repeat-guard` |
| **Tier 2** | **Qwen4-35B-A3B** (`:8090`, `qwen4-35b-a3b`) | `vegajet-qwen4` (`175 W`, `q4_park` SSD) | `16` (`250K`) / `30` (`118K`) | `68.0 s` / **10 min (`600 s`)** | Wide 8–16 worker coding fanouts, bulk map/extract |
| **Tier 3** | **Mistral 5 Nano** (`:8137`, `mistral-5-nano`) | `nano-fast` (1–4) / `nano-swarm` (5–10), `175 W` | `4` / `8` (cap 10) | `102.9–111.1 s` / **17 min (`1020 s`)** | Heavy 45+ min multi-file & bug-hunt sprints (`-concise` opt-in only) |
| **Tier 4** | **DeepSeek V4.1 Flash IQ1_M** (`:8110`, `ds41-iq1m`) | `vegajet-ds41-iq1m` (`42f812a1`, resident `iq_serve` + DSpark Q3, `175 W`) | `1` (`C=1`) | `96.7–98.2 s` NVMe / `0 s` Turn 2+ / **15 min (`900 s`)** | Apex solo escalation (`110–155 tok/s`, `VmSwap == 0` guard; explicit only) |

## Pipeline Depth by Job Duration
- **< 20 min:** **1-Tier Sticky** (`model="auto"` stays on whichever VRAM-resident model is warm; `0 s` swap tax).
- **20–60 min wide sweep:** **2-Tier `Qwen4 -> HY4.1`** (`55 s` switch; skips Nano's `103–111 s` load).
- **45+ min multi-file sprint:** **2-Tier `Nano -> HY4.1`** (or Nano-only).
- **Multi-hour / apex escalation:** Escalate hard leftovers to **DS4.1 IQ1_M (`:8110`)** in a single batched wave (`X-Swarm-Force-Switch: 1`).

## Commands & Sub-Profile Controls
```bash
# Unified CLI via vegajet-run (or direct ~/.local/bin/* symlinks)
./vegajet-run delegate --status
./vegajet-run router --swarm --port 8150 --auto-switch
./vegajet-run swarm fanout --model auto --workers 4 --task task.md --repo /path/to/repo --verify 'pytest -q {}' --out /srv/dev-bulk/swarm-work/f1
./vegajet-run swarm relay  --model hy41 --legs 3 --task task.md --repo /path/to/repo --verify 'cmd {}' --out /srv/dev-bulk/swarm-work/r1
./vegajet-run swarm escalate --failures fails.jsonl --to-model ds41 --out /srv/dev-bulk/swarm-work/e1

# HTTP headers on :8150/v1:
#   X-Swarm-Effort: max | high | medium | low | off
#   X-Swarm-Profile: nano-fast | nano-swarm | qwen4-250k | qwen4-118k
#   X-Swarm-Force-Switch: 1   (override sticky MEWD for batched escalations)
```

## DeepSeek V4.1 Flash IQ1_M (`:8110`) Measured Speed Profile (`175 W`, 384E + DSpark Q3)
- **Cold Load:** `96.7 s` from NVMe `/srv/ai/hot` (`98.2 s` via `swarm-router`, down from `218.5 s` on SATA); **`0 s` reload on Turn 2+** (`0.59–0.62 s` wall time via resident `serve-v1/iq_serve`).
- **Prefill:** **`547–603 tok/s`** at default `--slots 36` (`320–328 tok/s` at `--slots auto` / 140 slots).
- **Decode — Real World vs. Peak:**
  - Hard/unpredictable prose (novels): `75.2` plain / `~74–76 tok/s` drafted (short ~1.2K), `68.4` plain / `~67.6 tok/s` drafted (1M).
  - Real-world technical / Q&A / reasoning: **`~78–87 tok/s`** short (`~78.4` clean prose avg, `86.9` Q&A); **`77.5–90.5 tok/s`** at 1M (`77.5` at 36 slots / `86.6` at 140 slots; arXiv papers `85.6–90.5`).
  - Peak structured math / code / edits: **`110–155+ tok/s`** (`155.2` Turn 1 / `114.5` Turn 2 live on NVMe at `175 W`; repetitive edits up to `~140–160+`).
  - Typical coding/reasoning session starting from short–medium context: **`~550–600 tok/s` prefill** and **`~80–115 tok/s` decode** (`VmSwap == 0`, `C=1`, 69/384 experts offloaded to host DDR4).
