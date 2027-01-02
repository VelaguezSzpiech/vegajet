---
name: gpuq-speedups
description: Tools built 2026-12-24/25 to run the MI50 queue faster (fans, page, grouping, load-once batching) and how to switch each off
metadata:
  type: project
---
User wants the GPU queue to run down fast and unattended, and no card time spent on tiny tests (2026-12-25).
- `gpuq-hyper` (fans 100 % when 5+ wait), `gpuq-web` (http://127.0.0.1:7799): `/srv/dev/projects/gpuq-hyper`, `/srv/dev/projects/gpuq-web`
- One-card jobs side by side ahead of big ones, max 120 s per big job; off: create `/etc/gpuq/no-grouping`
- Load-once batching: `/srv/dev/projects/gpuq-batch` (README there); DeepSeek opt-in off: delete `ds41-iq1m/main/work/holder/ENABLED`
- Broker changes need a restart that drops waiting jobs: use `gpuq-coordinator/switch_broker.sh` and agree the pause with the DeepSeek and Hy4.1 sessions first

**Why:** the cards are the bottleneck of all engine work.
**How to apply:** test queue changes on the CPU fixture, not on the live cards. See [[ds41-iq1m-engine]], [[hy41-flash-engine]].
