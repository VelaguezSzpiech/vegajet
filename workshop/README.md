# Workshop: the working files behind VegaJet

Notes, scripts, patches, logs, skills and benchmark records from the three-card MI50 workstation where VegaJet is built. Published as a record. **Nothing here is a supported interface.** Numbers in old notes may be superseded, and some notes contradict later ones. Supported code lives in the rest of this repository.

Snapshot: 2027-01-02. To test something without a card, start with [docs/OFFLINE_TESTING.md](../docs/OFFLINE_TESTING.md).

## Two parts

Notes, skills, scripts and small tables are in this folder. Logs, telemetry, large tables and source variants are in the release asset `workshop-logs.tar.zst`, with the same folder names:

```bash
gh release download workshop-data-20270102 -R VelaguezSzpiech/vegajet -p workshop-logs.tar.zst
tar --zstd -xf workshop-logs.tar.zst      # creates workshop-logs/
```

## Contents

| Folder | What it is | Files here | Files in the release |
|---|---|---:|---:|
| [agent-memories](agent-memories) | What the agents remembered between sessions: decisions, lessons, dead ends | 51 |  |
| [agents](agents) | Instructions and settings of the agent tools used here (Claude Code, pi, Vibe, shared) | 7 |  |
| [antigravity-hy41](antigravity-hy41) | Antigravity reports about Hy4.1 | 2 |  |
| [antigravity-sessions](antigravity-sessions) | Plans, task lists and reports of the Antigravity (Neon) speed sessions | 88 |  |
| [climb-state](climb-state) | State and proposals of the hillclimb loop | 3 |  |
| [ds41-iq1m](ds41-iq1m) | DeepSeek V4.1 Flash: lanes, notes, scripts, patches | 2406 | 5988 |
| [ds41-swarm](ds41-swarm) | DeepSeek V4.1 swarm: handoffs, docs, fast lab, worker notes, logs | 475 | 1033 |
| [engine-notes](engine-notes) | Notes of earlier engine branches and audits | 283 |  |
| engine-trees | Source of engine variants that differ from this repository |  | 1173 |
| [first-guards](first-guards) | The first temperature guards | 25 |  |
| [gpu-broker](gpu-broker) | First GPU broker | 4 |  |
| [gpuq-batch](gpuq-batch) | Batch runs on one model load | 5 |  |
| [gpuq-coordinator](gpuq-coordinator) | GPU queue, holds, diagnosis, services | 31 |  |
| [gpuq-hyper](gpuq-hyper) | Fan boost for busy queues | 3 |  |
| [gpuq-noreset](gpuq-noreset) | Card fault guard and card reset (kernel module left out, GPL) | 11 |  |
| [gpuq-web](gpuq-web) | Queue web page | 5 |  |
| [hillclimb-research](hillclimb-research) | Research behind the hillclimb loop | 3 |  |
| [hy41-flash](hy41-flash) | Hy4.1 Flash: lanes, notes, scripts, patches, results | 2434 | 4488 |
| [hy41-speed-session](hy41-speed-session) | **The Hy4.1 speed session.** Start with [LESSONS-AND-PLAYBOOK.md](hy41-speed-session/LESSONS-AND-PLAYBOOK.md) | 666 | 1076 |
| [installed](installed) | Installed launchers and guard programs | 44 |  |
| [irongate](irongate) | Notes and experiments of the MI50 simulator. The working version is [tools/irongate](../tools/irongate) | 43 |  |
| [irongate-data](irongate-data) | Small tables of the simulator | 37 | 41 |
| [kernel-logs](kernel-logs) | GPU, PCIe and memory-error lines of the kernel log | 80 |  |
| [live-servers](live-servers) | Start scripts and settings of the daily servers | 36 |  |
| [local-ai](local-ai) | MI50 knowledge base, benchmark runs with telemetry, incidents, monitoring scripts | 1453 | 1569 |
| [mi50-blueprint](mi50-blueprint) | MI50 system blueprint | 9 |  |
| [mi50-clean](mi50-clean) | KFD engine experiments and benchmarks | 91 |  |
| [mi50-kfd-engine](mi50-kfd-engine) | KFD engine notes | 13 |  |
| [mistral-nano](mistral-nano) | Mistral 5 Nano: lanes, notes, audits, logs | 4503 | 4901 |
| [mri](mri) | MRI tables of all engines: where the time of a token goes, per layer, part, kernel and card | 133 | 43 |
| [nano-vibe](nano-vibe) | Mistral 5 Nano worker launcher | 11 |  |
| [notes](notes) | Model history and audits | 4 |  |
| [omp-local-router](omp-local-router) | Local model router for OMP | 7 |  |
| [qwen4-race](qwen4-race) | Qwen4: lanes, notes, scripts, patches, results | 801 | 2472 |
| [qwen4exp-logs](qwen4exp-logs) | Logs of the Qwen4 experiments | 161 |  |
| [replays](replays) | Workload replays | 2 |  |
| [rig-results](rig-results) | Rig results | 3 |  |
| [skills](skills) | Shared agent skills: vegajet, hillclimb, irongate-loop, mri-export, local-swarm, nano-swarm and others | 60 |  |
| [skills-omp](skills-omp) | Skills the OMP agents wrote: speed measurement, attribution, kernel audits | 49 |  |
| [torchspec-vegajet](torchspec-vegajet) | Draft model training from recorded traffic | 33 |  |
| [vegajet-audit-20261228](vegajet-audit-20261228) | Engine audit: briefs, reports, proposals | 35 |  |
| [vegajet-ops](vegajet-ops) | `vj` workflow tool, knowledge base, gates | 38 |  |
| [vegajet-spine](vegajet-spine) | Early shared spine package | 8 |  |
| [vegajet-vllm-plugin](vegajet-vllm-plugin) | vLLM plugin | 33 |  |
| [workstation](workstation) | GPU queue, storage and fan guides | 4 |  |
| [xray-reports](xray-reports) | Kernel X-ray reports | 8 |  |

## What was changed before publishing

- `$HOME`, `$MNT` and `$AI_MODELS` replace private paths, so many scripts need their paths set before they run. `HOME` can also appear inside a folder name.
- `<pci-XX>`, `<mac>`, `<uuid>`, `<private-ip>`, `<email>`, `<serial>`, `<machine-id>`, `<session>` and `<redacted>` replace identifiers. `[quote removed]` replaces chat messages.
- Kernel logs hold only lines about the GPUs, PCIe and memory errors.
- Left out: model weights and other binaries, conversation transcripts, VBIOS files and flashing scripts, login and account details, backups, work on other projects, and third-party source trees.
- Identical files are stored once. The Git history of the source folders is not included.

## License

First-party files are under the repository license (AGPL-3.0-only). Patches against other projects and files with their own notice keep the license of that project.
