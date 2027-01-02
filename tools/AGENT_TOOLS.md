# Agent, swarm and workstation tools

Everything used to run agents, local swarms and the GPU queue on the development machine.

```bash
tools/setup_agent_tools.sh --dry-run   # show the links it would make
tools/setup_agent_tools.sh             # link skills and commands into your home folder
```

It links skills into `~/.agents/skills` and `~/.claude/skills`, and commands into `~/.local/bin`. It never replaces your files, installs no service and starts nothing.

## Swarms and loops

| Want to | Use | Guide |
|---|---|---|
| Send work to several isolated workers, relay or escalate it | `swarm fanout`, `swarm relay`, `swarm escalate` | [local-swarm](../.agents/skills/local-swarm/SKILL.md) |
| Let workers improve, check and repeat until done | `nano-loop` | [nano-loop](../.agents/skills/nano-loop/SKILL.md) |
| Run up to ten Mistral 5 Nano answers at once | `nano-delegate --batch` | [nano-swarm](../.agents/skills/nano-swarm/SKILL.md) |
| Run 1-4 Nano workers through Vibe | `nano-vibe-worker`, server: `nano-vibe-fast` | [Vibe profile](swarm/vibe/README.md) |
| Use Pi with local models | `pi-nano`, `pi-swarm`, `pi-ds41`, `pi-hy41` | [Pi model list](swarm/pi/models.json) |
| Ask one local model | `hy41-delegate`, `qwen4-delegate`, `ds41-delegate`, `swarm-delegate` | [workload rules](swarm/WORKLOAD.md) |
| Route requests between local models | `swarm-router` | [local-swarm](../.agents/skills/local-swarm/SKILL.md) |
| Keep improving a measured number, restart dead lanes | scripts in the skill | [hillclimb](../.agents/skills/hillclimb/SKILL.md) |
| Run a long unattended campaign | `swarm/campaign/campaign.py` | [campaign](swarm/campaign/README.md) |
| Review code with five Vibe workers | script in the skill | [vibe-panel-audit](../.agents/skills/vibe-panel-audit/SKILL.md) |
| Add a model to the Oh My Pi router | `swarm/omp-router/router.py` | [add a model](swarm/omp-router/ADD-A-MODEL.md) |

`swarm/claude/` holds the Claude Code `/advisor`, `/astra` and `/go` commands and their hook.

## Engine work and GPU access

| Tool | Purpose |
|---|---|
| [`vj`](vj/README.md) | One workflow for all engines: status, experiments, sweeps, factory, playbook |
| [`gpuq`](rig/docs/GPUQ.md) | GPU queue: client, root service, batch runner, web page and card-hang guard in `tools/gpuq/` |
| [`tools/rig/`](rig/docs/FANS.md) | Power, clock, fan and PCIe scripts with their systemd units |
| [`irongate`](irongate/README.md) | Kernel simulator, no GPU needed |

## Before you use it on your machine

- **Requirements:** Python 3.12, `pip install pyyaml numpy pytest`, and the harness you want (Pi, Mistral Vibe, Claude Code). `nano-vibe-worker` uses packages installed with Mistral Vibe. `nano-loop` runs checks in `bwrap`, which needs unprivileged user namespaces.
- **Models:** local workers need a running model server. No weights are included.
- **Paths:** tools default to the development machine's layout (`/srv/dev`, `/srv/dev-bulk`, `/srv/ai`). Change them to match yours.
- **Placeholders:** `<pci-48>`, `<machine-id>` and `<uuid>` replace real hardware identifiers. Set the queue's cards with `GPUQ_BDFS=first,second,third` in `gpuq.service`. Edit the scripts in `tools/rig/` before use.
- **systemd units:** some contain `$HOME`, which systemd does not expand. Fill it in first: `envsubst '$HOME' < unit.service`.
- **Hardware scripts:** `tools/rig/` and `tools/gpuq/card-guard/` change power, clocks and fans or reset cards. They were written for three MI50 cards in one workstation. Read them before running any as root.

## Tests

None of these needs a GPU.

```bash
python3 -m pytest -q tools/vj/tests/test_{factory,kb,sweep,replay_suite,playbook_and_init}.py
(cd tools/gpuq/coordinator && python3 test_service.py && python3 test_drain.py && python3 test_grouping.py)
(cd tools/swarm/vibe/tests && python3 test_v15_protocol.py && python3 test_vibe_wire.py)
(cd .agents/skills/nano-loop/tests && python3 test_flow.py && python3 test_nano_loop.py)
```

Some tests need the original workstation: `card-guard/test_cardreset.py` reads its kernel log, `coordinator/test_hardened.py` needs the queue's fixture service, and the campaign tests need Hermes and `FIXTURE_REPO`.
