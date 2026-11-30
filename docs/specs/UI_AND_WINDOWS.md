# Spec — Web UI and the Windows strategy

## Part A — Web UI (v0.1.5, Jan 4)
**Shape:** a single-page app embedded in the `vegajet` binary (static assets compiled in), served at `http://127.0.0.1:8080/` by `vegajet serve`. No Electron in v1, because any browser on any OS works and it keeps the zero-dependency promise.

| Panel | Contents |
|---|---|
| **Rig** | Cards, ISA, VRAM bar per card, live temp / power / HBM BW, ECC counters (from `doctor` + telemetry; the T-25 power fix is a prerequisite) |
| **Advisor** | Model Advisor table, filter by goal, one-click "Download + Pack + Serve" |
| **Plan** | Shows the AutoPack/AutoCut plan as a stacked bar per card (weights / KV / workspace / RAM offload) and lets you nudge quality↔speed with a slider that re-plans live |
| **Chat** | Minimal chat + tool-call viewer. Speculation stats (acceptance rate, multiplier) visible |
| **API** | Shows API keys, endpoints, copy-paste snippets for OpenAI / Anthropic SDKs, Claude Code, Cline, OpenHands |
| **Logs** | Structured logs, `doctor` warnings, qualification reports |

Security: binds to localhost by default, `--listen 0.0.0.0` requires an API key, and the UI is behind the same key.

## Part B — Windows: the honest constraint
VegaJet's speed comes from talking straight to Linux's **`/dev/kfd`**, which **does not exist on Windows**. On top of that:
- **Instinct MI50/MI60/MI100 have no AMD Windows display/compute driver.** (Community VBIOS cross-flashing to Radeon Pro VII exists. VegaJet must **not** recommend or ship it. The plan already bans VBIOS image files.)
- **WSL2 doesn't expose `/dev/kfd` for these cards.** AMD's WSL support targets recent Radeon consumer GPUs.

So "VegaJet on Windows with MI50s" can't mean the Linux engine compiled for Windows. Three paths, in order:

| Path | What the Windows user gets | Cards | Effort | Target |
|---|---|---|---|---|
| **1. Windows client** | Native `vegajet.exe` (UI + advisor + CLI) that drives a VegaJet node on the LAN or in the same box via a Linux VM | all | Low: the UI and API are already HTTP | **Jan 4** |
| **2. VegaJet Live USB / appliance** | Boot a minimal immutable Linux image (VegaJet + drivers + UI) from USB or a second SSD; manage it from Windows in the browser. "Windows users" never touch a Linux shell | all supported | Medium: image build (mkosi/Nix), auto-start, Wi-Fi/LAN onboarding | **Mar 29** |
| **3. Native Windows backend (Vulkan compute)** | `vegajet.exe` runs on the GPU directly through AMD's Windows driver, using Vulkan compute shaders (`VK_KHR_shader_integer_dot_product` maps to dot4) | **Radeon VII, Radeon Pro VII** only (they have Windows drivers) | High: second backend with its own kernels; expect ~50–70% of the KFD path's speed | **Beta May** |

**Not recommended:** Hyper-V DDA passthrough as a mainstream path (Windows Server only, fragile with these cards). Document it as advanced at most.

**Messaging:** "VegaJet runs on Windows" is accurate for paths 1 and 2 on day one. For path 3, say "native Windows beta for Radeon VII / Pro VII". Don't promise MI50-native Windows.
