# Spec — Docking SDK: letting other projects build on VegaJet

**v1:** v0.2.0 (Feb 1) · **ABI stability promise:** v1.0

## The base concept
VegaJet is **the engine people dock onto**: agent frameworks, coding tools, RAG stacks, RL trainers, game NPC systems, research code. For that to work, docking needs a contract that stays stable for years.

## Three docking surfaces
| Surface | For | Contract |
|---|---|---|
| **1. Network API** | Most projects (any language) | OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`; Anthropic `/v1/messages` with tool use; VegaJet extras under `/vj/v1/*`: `logprobs` (exact target), `plan`, `fit`, `hot-swap` (LoRA/weights), `metrics`. Versioned, OpenAPI spec published |
| **2. C ABI — `libvegajet`** | Engines, games, embedded use | `vj_open()`, `vj_plan()`, `vj_load()`, `vj_generate()` with callbacks, `vj_kv_*`, `vj_close()`. Opaque handles, plain C structs with size fields for forward compatibility, semver |
| **3. Plugins** | Extending the engine | Hooks: `on_model_load` (new architectures via IR op registration), `sampler` (grammar/FSM, custom samplers), `scheduler` (batching policy), `transport` (new interconnects), `telemetry` sinks. Plugins are `.so` + manifest, with versioned hook API |

Python (`pip install vegajet`) and Rust bindings wrap the C ABI.

## Licensing decision (needed in Week 1)
VegaJet is **AGPL-3.0-only**. That's good for keeping the engine open, but:
- **Linking `libvegajet` into a program** makes the combined work AGPL. Many projects (MIT/Apache tools, commercial-friendly apps) can't do that.
- **Talking to `vegajet serve` over HTTP** doesn't make the client AGPL. The network API is the clean docking boundary.

Pick one and write it down in `LICENSING.md`:
| Option | Effect | Fits "dock anything"? |
|---|---|---|
| A. Keep everything AGPL; network API is the docking boundary | Simple; ABI docking only for AGPL-compatible projects | Partly |
| B. **AGPL engine + permissive (MIT/Apache-2.0) client SDKs, bindings, plugin headers** | Network and client libraries usable anywhere; engine stays protected | **Yes (recommended)** |
| C. Add a linking exception to the AGPL for the C ABI | Broadest docking; weaker copyleft. Needs all copyright holders to agree (CLA or sole authorship) | Yes |

Related: if you won't dual-license, replace the CLA with a **DCO** (Signed-off-by). That lowers friction for the contributors docking projects bring in.

## Reference docks to build (proof the SDK works)
1. **Claude Code / OpenCode / Cline router config** (Anthropic `/v1/messages`).
2. **OpenHands** multi-agent swarm on `B=4..16`.
3. **verl / TRL rollout worker** (post-1.0, but design `logprobs` + `hot-swap` endpoints now).
4. **A llama.cpp-compatible CLI shim** so existing scripts switch with one flag.

## Acceptance (v0.2)
- OpenAPI spec + C header frozen and tagged `sdk-v1`.
- 3 reference docks run in CI against a 1-GPU nightly box.
- Plugin "hello op" adds an elementwise op to a model without touching core.
