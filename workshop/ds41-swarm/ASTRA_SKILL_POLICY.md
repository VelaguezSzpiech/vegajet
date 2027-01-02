# Reading for workers

Read what your task touches. All paths are under `/srv/dev-bulk/vj-ds41-swarm/repo`.

| Your task | Read |
|---|---|
| Any delegated lane | `.agents/skills/vegajet-workflow-and-mri/references/offline-gate.md` |
| A kernel | `.agents/skills/amd-mi50-hip-kernels/references/gfx906-mi50-isa.md` |
| Something crossing cards | `.agents/skills/vegajet-mi50-runtime/references/bar0-tp3.md` |
| DS4.1 packs or model rules | `.agents/skills/vegajet-mi50-runtime/references/ds41-and-lessons.md` |
| Speculation | `.agents/skills/vegajet-mi50-runtime/references/mtp-and-spec.md` |
| A new idea | `docs/kb/MEASURED_LESSONS.md`, then the Iron Rule |

Training, packing and evaluation scripts should use the hardware that is there: all allowed cards, the CPU threads that are free, and the NVMe drives. One-card or single-threaded loops have wasted hours here.

Deliver `lane.patch`, gated `.hsaco` files, a three-column `SHA256SUMS` and `RESULT.md` with the exact live command. Engines and effort: `SWARM_ROUTING_POLICY.md`.
