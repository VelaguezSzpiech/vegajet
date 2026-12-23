---
name: vegajet-iron-rule
description: Check a VegaJet optimization against the Iron Rule math engine (vj-math, also called the iron gate). Use before building a new kernel, fusion, quantization or offload idea, to compare a compiled .hsaco with its proposal, or to record what a live run showed.
---

# Iron Rule

An offline model of the three MI50s and the packed models. It lives in [`tools/iron_rule`](../../../tools/iron_rule/README.md); below, `iron-rule` is the launcher in that folder.

## What a verdict means
`PROVED` means the idea breaks no modeled limit. It does not mean faster: kernels it passed have measured slower on the cards, and one gave wrong output. Use it to drop impossible ideas early, then measure.

`DISPROVED` usually saves you the build. If you think the model is wrong, say which input and show the measurement; do not edit a sealed file to get a pass.

| Exit | Meaning |
|---|---|
| 0 | Proved, or OK |
| 1 | Usage or input error |
| 2 | Not proved |
| 3 | A sealed spec does not match its checksum. Stop and report it |

## Commands
```bash
iron-rule list                                   # sealed hardware, models, baselines
iron-rule inspect --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 --workload all
iron-rule what-if --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 --workload repeat128 --delta-ms -6.5 --accepted 4.8 --target-tok-s 100
iron-rule schema                                 # proposal format
iron-rule prove --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 --proposal proposal.json
python3 tools/iron_rule_compiler_gate.py --hw HW --proposal proposal.json --hsaco cand.hsaco --baseline-hsaco base.hsaco
```
`compose` checks a stack of flags for conflicts and `offload` models RAM and NVMe tiers. Run any of them with `--help` for the arguments.

## Known gaps
- **BAR0 is modeled at 24 GB/s.** Measured: 12.98 GB/s between the x16 cards and about 6.85 GB/s to or from the x8 card ([rig policy](../../../docs/RIG_POLICY.md)). Treat every forecast that depends on transfer size as too optimistic until the sealed value is corrected.
- Dense-kernel savings predicted from per-kernel profiles did not appear on the cards.
- Record live results with `iron-rule learn` and in [measured lessons](../../../docs/kb/MEASURED_LESSONS.md).

## Lossy ideas
Set `quality_tier` and a `bounded_quality` block with measured evidence: teacher-forced KL and top-1 over at least 4,096 tokens. These proofs count on a separate scoreboard and never support a lossless claim.

## Sealed files
`specs/` is locked by checksum so that a proposal cannot change the hardware to fit itself. Changing a spec needs new measurements and the owner's agreement, followed by `tools/seal_specs.py`.
