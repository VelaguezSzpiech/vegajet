# VegaJet

**Run large language models on retired AMD Instinct MI50s.** VegaJet drives Linux KFD directly with its own `gfx906` kernels. No CUDA, cloud service or ROCm runtime in the inference path. [AGPL-3.0-only](LICENSE).

I started with two used cards and a question: how fast could they run Ornith-122B? Today three 32 GB MI50s run **DeepSeek-V4.1-Flash-1214** with a **1,048,576-token window** and multi-token prediction (MTP).

[Ready-made engines](#ready-made-engines-for-three-mi50-cards) · [DeepSeek recipe](docs/DEEPSEEK-V41-MI50-RECIPE.md) · [Quickstart](#quickstart-deepseek-on-three-mi50s) · [Build](#build-from-source) · [Roadmap](#full-project-roadmap--goal) · [Historical benchmarks](#full-benchmarks)

## Unified 3-Layer VegaJet Engine for Three MI50 Cards

VegaJet combines a shared **Layer 1+2 C++20 Spine** (`core/spine/`, `ops/kernels/spine/` — unified HBM/junction/VrMem1 thermal guard, FP16 + row-scaled INT8 BAR0 AllReduce, 0 ms SuffixTrie + SpecFit cascade, and Two-Stage Quest 1M sparse indexer) with **Layer 3 pluggable tuned `gfx906` kernel packs** so every model keeps 100% of its hand-tuned throughput behind one CLI (`vegajet-run`):

```bash
./vegajet-run doctor
./vegajet-run build spine                  # shared C++20 spine + unit tests + gfx906 Quest kernel
./vegajet-run plan <model.gguf>            # auto-size TP=3 VRAM, context window & swarm slots
./vegajet-run onboard <model.gguf> --name <id>  # Day-0 architecture map + profile scaffolding
./vegajet-run verify --input <report.json> # parity (>=630/640), KL (<0.002), recall & tool-JSON gate
./vegajet-run router --port 8080           # single-endpoint localhost proxy with auto model switching
./vegajet-run router --swarm --port 8150 --auto-switch  # 4-tier sticky wave router (HY4.1/Qwen4/Nano/DS4.1 IQ1_M)
./vegajet-run swarm fanout --model auto --workers 4 --task task.md --verify 'pytest -q {}' --out /tmp/f1
./vegajet-run delegate --status            # probe all local swarm tiers & router
./vegajet-run download qwen4 && ./vegajet-run build qwen4
./vegajet-run serve qwen4 --profile coding-single
```

See [docs/SWARM.md](docs/SWARM.md) for the complete 4-tier local swarm architecture (reload-calibrated MEWDs, unrestricted `max` effort default with zero-restart live toggles, sub-profile routing, and clean-room `fanout`/`relay`/`escalate`).

| Name | Model | One chat, tok/s | Several chats, together | Context | State |
|---|---|---:|---|---:|---|
| `qwen4` | [Qwen4-35B-A3B](docs/models/QWEN4.md) UD-Q4_K_XL | 293–419 with drafts | 492 (4 chats), 30×118K swarm | 122,880 | ready |
| `hy41` | [Hy4.1 Flash](docs/models/HY41.md) IQ3_S + DFly2.1 Q8 | 152–205 with drafts | up to 4 chats | 1,048,576 | ready |
| `mistral-nano` | [Mistral 5 Nano](docs/models/MISTRAL5_NANO.md) 95B-A7B Q8 / Turbo INT8 | up to 272 with MTP | 89.05 Q8 / 93.30 Turbo × 10 chats @ 250K | 250,880 | ready |
| `deepseek` | [DeepSeek V4.1 Flash 1214](recipes/deepseek-v4.1-flash-1214/README.md), Recipe E / GIGA | 105–140 with drafts | one chat at a time | 1,048,576 | ready after pack |
| `deepseek-iq1m` | [DeepSeek with all experts](docs/models/DEEPSEEK_IQ1M.md), part in host RAM | 38 without drafts | — | 1,048,576 | experimental |

Measured on one rig in December 2026; the linked guides give the conditions. All need exactly three MI50 32 GB cards with large BAR, forced airflow and 64 GB of host RAM. Compiled and tested with TheRock ROCm 7.12; set `VEGAJET_ROCM_PATH` to yours.

**No MI50?** [Test ideas and kernels on any CPU](docs/OFFLINE_TESTING.md) with the [simulator](tools/irongate/README.md). Notes, logs, agent skills and MRI recordings from building these engines are in **[vegajet-workshop](https://github.com/VelaguezSzpiech/vegajet-workshop)**. Swarm, loop and GPU queue tools: [tools/AGENT_TOOLS.md](tools/AGENT_TOOLS.md). Draft model training: [torchspec-vegajet](https://github.com/VelaguezSzpiech/torchspec-vegajet).

**Tune them further:** [Iron Rule](tools/iron_rule/README.md) (checks an idea offline, with specs for all four), [X-Ray](docs/VJ_XRAY.md) (finds the slowest phases), [MRI](tools/mri/README.md) (time per kernel), and the [tools map](docs/TOOLS_MAP.md).

## DeepSeek on 3× MI50

**Recipe E** keeps 136 routed experts in each of 40 layers. **GIGA** uses signed FITQ `t3/32` to keep 808 more experts in the same 30.2 GiB per-card budget. Both keep the original FP8 Engram tables on disk and use a separate 44-expert selection for each of the three draft stages.

| Pack | Routed experts | Calibration saliency retained | Status |
|---|---:|---:|---|
| Recipe E · Q3 | 5,440 | 94.85% | Live on three MI50s |
| GIGA · FITQ `t3/32` | 6,248 | 96.92% | Live; Verified (see Final Live-Verified Benchmarks below) |

Saliency measures how much of the experts’ weighted output the selection keeps on calibration data. **It is not a quality score.** Matching the original model on real tasks is the goal, not a result we’ve established.

### Live decode benchmarks

Recipe E, one stream, TP=3, 1M context allocated, up to 12 rows verified together. Each cell is one uninstrumented decode, in tokens/s. Loading and prompt processing are excluded.

| Prompt | Input → output tokens | Checkpoint | Follow-up |
|---|---:|---:|---:|
| Explain eigenvectors | 31 → 64 | 114.92 | **115.16** |
| Complete a Python LRU cache | 45 → 64 | **134.22** | 132.91 |
| Continue a repeated sequence | 91 → 128 | 286.67 | **287.32** |

All three ranks granted `M=12`. Output hashes matched across both runs and their profiled repeats. The repeated sequence used suffix matches for every step. Don’t use its rate to size an interactive coding server. These short probes did **not** test retrieval or prefill at a million tokens.

### Quickstart: DeepSeek on three MI50s

Start with a [GPU source build](#build-from-source) and a [verified Recipe E pack](docs/DEEPSEEK-V41-MI50-RECIPE.md). This is a development feature, not part of the Ornith alpha. Read [Safety](#safety) first. Use a clean shell on an admitted, monitored rig with exclusive use of all three cards.

```bash
PACK="$HOME/vegajet-packs/recipe-e"
VJ_ALLOW_GPU=1 VEGAJET_VRAM_ARENA_GIB=30.2 VEGAJET_DS41_VERIFY=12 \
VJ_DS41_DSPARK=1 VEGAJET_SPEC_CASCADE=1 VEGAJET_DSPARK_P_MIN=0.20 \
VEGAJET_DSPARK_SHORTLIST="$PWD/tests/data/dspark_shortlist_32k.bin" \
VJ_DS41_IKEY_MXFP4=1 VJ_DS41_COMPACT_VERIFY_ARENA=1 VJ_DS41_TIGHT_ROUTER=1 \
VJ_DS41_FAST_PREFILL=0 VJ_DS41_FAST_HEAD=1 VEGAJET_PREFIX_CACHE_DECODE=0 \
VJ_DS41_FITQ_T3=0 VJ_LOOP_GUARD=1 build-gpu/vegajet serve "$PACK" \
  --hsaco-dir "$PWD/build-gpu/hsaco" --gpu 0,1,2 --tp 3 --slots 1 --ctx 1048576 \
  --host 127.0.0.1 --port 8080 --model-id ds41 --max-body-mib 64 \
  --enable-thinking --reasoning-format auto
```

In another terminal:

```bash
curl -fsS http://127.0.0.1:8080/v1/status
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ds41","messages":[{"role":"user","content":"Explain an LRU cache."}],"temperature":0,"max_tokens":512}'
```

See the [full recipe](docs/DEEPSEEK-V41-MI50-RECIPE.md) for packing, the exact benchmark prompts, Pi setup and quality checks.

## Full Project Roadmap & Goal

**Goal:** run a private coding assistant with long context on used hardware, then reuse the engine across model families. Our [quality target](docs/specs/AUTOCUT.md) is at least 98% of the unpruned reference’s task score and mean KL divergence at most 0.02. Neither DeepSeek pack has cleared both tests yet.

| Milestone | Done | Next |
|---|---|---|
| Starting point | Ornith-122B on two cards, then three. A common engine for more architectures. | Keep these models as regression tests. |
| Stage 1 · Raw decode | Recipe D: **106.71 tok/s** with one token per step. | Protect this baseline when changing the engine. |
| Stage 2 · Draft and verify | DSpark proposals, suffix reuse, batched verification and prefix restore. | Measure uncached prefill and long-context retrieval. |
| Stage 3 · Recipe E | Calibrated pruning, protected experts, refitted weights and live 1M allocation with MTP. | Compare logits and task results with the original model. |
| Stage 3.5 · GIGA | Signed FITQ encoder, resumable GPU packing and grouped verification in source. | Finish the pack. Check memory, outputs, quality and speed on all three GPUs. |
| Stage 3B · Quality recovery | Training and reload flow tested on fixtures. | Train on the real pack and retest after merging the updates. |
| Beyond DeepSeek | Shared profiling and model planning tools. | Generalize cache, replay and drafting. Target Mistral 5 Nano, then Qwen4 single-stream and replica serving. |

### Universal engine: December 11, 2026

The [model controller](docs/kb/LOOP.md#model-driven-controller) audits a model and ranks optimization work. Its [HY4-Flash reference](docs/STATE.md) was 71.90 ms/token at `M=1`, with 16/16 tokens matching.

### Historical Universal Engine Baseline (`feat/universal-engine` @ `ad1fda6`)

Earlier three-card power limits. See the [TP=3 scorecard](docs/qualification/SCORECARD_TP3.md).

| Model | Warm decode | Prefill |
|---|---:|---:|
| Qwen4-35B-A3B-UD-Q4_K_XL | 99.6–104.1 tok/s | 924.5 tok/s, 512 inputs |
| Flint Q8_0 | 73.1 tok/s | — |

### Historical `v0.1.x` Ornith Single-Model Baselines

Two-card development builds reached **165.22 tok/s raw** and **357.07 tok/s Hybrid** on repeated code at 128 output tokens. These were tuned runs, not packaged defaults.

### New in v0.1.2: faster verify and AllReduce

On three cards, better weight reuse and peer transfers brought Ornith to **175.6 tok/s raw** and **418.2 tok/s Hybrid** on repeated code. Both compared 129 tokens against raw decode. [Changelog](CHANGELOG.md).

### New in v0.1.1: three cards

Added `--tp 3`, suffix drafting and a faster verifier. See the [three-card results](#full-benchmarks).

## Why it matters

Used MI50s still have fast HBM2. A local endpoint lets existing tools use it without sending prompts to a hosted model.

## Why I built it

Fitting the weights was the first problem. Keeping the cards busy while they exchanged results over PCIe was the interesting one. VegaJet grew out of measuring both.

## Supported configuration

| Path | Hardware | Scope |
|---|---|---|
| DeepSeek development build | 3× MI50 32 GB, BAR0 peer access | Recipe E measured with `bench`; one GPU serving slot. GIGA experimental. |
| Ornith `v0.1.x` | 2× MI50 32 GB | GPU serving. Three-card benchmarks from v0.1.1; not a three-card serving qualification. |
| CPU tools | Linux, modern C++ compiler (see prerequisites) | Planning, tests and mock HTTP server |

No MI60 or 16 GB GPU qualification is implied.

## Quickstart: install and serve a local bundle

For Ornith, [build a bundle](release/linux/README.md) first. No prebuilt bundle or model weights are distributed. From its extracted directory:

```bash
./install.sh --prefix "$HOME/.local"
"$HOME/.local/bin/vegajet" serve "$HOME/weights/Ornith-model" --tp 2 --port 8080
```

Replace the model path with your local GGUF. For a CPU-only smoke test, use `vegajet serve --mock --port 8080`.

## HTTP server and client APIs

| Use | Endpoint |
|---|---|
| Health and model ID | `GET /health`, `GET /v1/models` |
| OpenAI chat and streaming | `POST /v1/chat/completions` |
| Anthropic Messages | `POST /v1/messages` |
| Monitoring | `GET /metrics`; development builds also expose `GET /v1/status` |

Use `http://127.0.0.1:8080/v1` for OpenAI clients or omit `/v1` for Anthropic. Use the advertised model ID. `vegajet-local` is a placeholder for unauthenticated loopback, not a password. DeepSeek supports streamed reasoning and parallel tool calls; one slot means requests queue.

## Hardware and host prerequisites

- Linux `amdgpu`, KFD and render-node permissions. Each card needs a 32 GiB BAR0 and PCIe peer access.
- Use CMake 3.21+ (including presets), Ninja, and a compiler supporting C++23 and `_Float16` for the default Linux build and test suite (GCC 13+ or Clang 15+). Core code defaults to C++17; the spine and selected tests use C++20 or C++23. Python 3 and NumPy are required for the full CPU test suite (on Ubuntu, install `python3-numpy`). GPU builds additionally need Linux KFD headers and a `gfx906` toolchain with `hipcc`, `clang-offload-bundler` and `llvm-objdump`. The reference build used TheRock 7.12.
- DeepSeek needs fast storage for the pack and original Engram shards. See the [memory budget](docs/DEEPSEEK-V41-MI50-RECIPE.md).

## Models

Ornith uses a compatible hybrid MoE GGUF. DeepSeek uses a converted pack directory, **not** a raw Safetensors shard. A successful model plan alone does not establish GPU support.

## Build from source

CPU tools and tests:

```bash
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
cmake --build build-cpu -j2
ctest --test-dir build-cpu --output-on-failure
bash tools/privacy_audit.sh
```

GPU engine and code objects:

```bash
cmake -S . -B build-gpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVEGAJET_CPU_ONLY=OFF -DVEGAJET_ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
cmake --build build-gpu -j2
build-gpu/vegajet doctor
```

Keep the executable and its `hsaco/` directory together. The optional [HIP packer](tools/FITQ_GPU.md) is a separate build.

<a id="full-benchmarks"></a>

## Recorded 3× MI50 32 GB scorecard (`v0.1.1`)

Ornith, build `226d3eb`, resident model, earlier power limits. Hybrid used repeated code and matched raw on 129/129 compared tokens.

| Workload | Tokens/s |
|---|---:|
| Raw, 128 outputs | 174.25 |
| Hybrid, 128 / 512 outputs | 390.50 / 383.96 |
| DFlash2 alone, 128 outputs | 262.85 |
| Four independent sequences, aggregate | 213.66 |

## Recorded 2× MI50 32 GB scorecard (`v0.1.0-alpha.1`)

Ornith, build `496e61b`, no overrides.

| Workload | Tokens/s |
|---|---:|
| Raw, 128 outputs | 159.33 |
| Hybrid repeated code, 128 / 512 outputs | 311.04 / 295.43 |
| Prefill, 512 / 2,048 inputs | 1,258.66 / 1,342.88 |

### Exact parity oracles (named explicitly)

On that two-card build, greedy code matched `llama.cpp` on 32/32 tokens; prose matched 16/32. Hybrid matched packaged raw on 129/129 repeated-code tokens. Unfused MTP on prose matched raw on only 5/129. These comparisons do not describe DeepSeek.

## Explore the engine with your coding agent

Start with [AGENTS.md](AGENTS.md), then trace a request from [the CLI](cli/serve_cmd.cpp) to [the HTTP server](core/server.cpp). For a new model, see the [onboarding playbook](agent/ONBOARD_MODEL.md).

## Layout

[REPO_MAP.md](REPO_MAP.md) lists the main subsystems and entry points.

## Safety

- Run `vegajet doctor`. Resolve failures and review warnings. Use a matched, validated build and kernel set. Run one GPU job at a time and use the required broker on managed rigs.
- Supply forced airflow and independent thermal monitoring. The [reference rig](docs/RIG_POLICY.md) caps each of three cards at 200 W. Stop at 75 °C HBM, a kernel fault, lost telemetry or any uncorrectable or deferred memory error.
- DeepSeek: never exceed **30.2 GiB per GPU**. Before a cold load, pause other workers, require at least 40 GiB available host RAM and zero swap in use. Allow at least 40 seconds after a clean drain before reloading.

## Projected scaling: other models and rigs

The [project status](docs/plan/STATUS.md) records earlier performance goals. Don’t extrapolate one model’s repeated-code rate to another model, a full context or a different PCIe layout.

## What I’m working on next

First, compare Recipe E and GIGA on identical prompts. Then check whether training the smaller, shared parts of the model recovers quality without slowing down decode. See the [roadmap](#full-project-roadmap--goal).

## Credits and acknowledgments

I’m **Velaguez Szpiech (Vela)**, VegaJet’s creator and maintainer. Thanks to Gemini (Neon), Claude and Codex for help with kernels, serving, testing and packaging, and to Gemini Deep Research for the Vega 20 research.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). VegaJet is [AGPL-3.0-only](LICENSE). If you run a modified version as a network service, offer its users the corresponding source. See [third-party notices](THIRD_PARTY_NOTICES.md). Commercial licensing is available on request.

## Final Live-Verified 3× MI50 Benchmarks (`ctx = 1,048,576`, `M = 12`)

| Pack (`<= 30.2 GiB/rank`) | Overall KLD | High-Conf KLD | Top-1 % | Repeat128 (tok/s) | Code64 cold LRU (tok/s) | Prose64 (tok/s) | Peak HBM2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Recipe D** (baseline) | `0.4808` | `0.4662` | `87.50%` | `219.37` | `193.18` *(warm)* | `79.35` | — |
| **Recipe E Q3** (`5,440`E) | `0.4916` | `0.5571` | `75.00%` | **`288.90`** | **`137.77`** | **`117.21`** | `56 °C` |
| **GIGA FITQ `t3/32`** (`6,248`E) | **`0.2082` (`-56.7%`)** | **`0.1634` (`-65.0%`)** | **`93.75%`** | **`246.91`** | **`118.86`** | **`65.72`** | `54 °C` |

- **GIGA `6,248`E FITQ `t3/32`** (`29.72 GiB/rank` @ `1M / M=12`): cuts overall KL by **`-56.70%`** and high-confidence KL by **`-64.96%`** vs Recipe D (`2.36×` / `3.41×` lower KL than Recipe E Q3), lifting Top-1 to **`93.75%`** and cutting ΔPPL `2.67×` (`1.243 → 0.466`), with cold prefill up to **`1,466 tok/s`**.
