---
name: vegajet-math-engine
description: Agent-native formal math gate (`vj-math`) to prove optimization proposals and verify compiled kernels before editing VegaJet code.
---

# `vj-math` — Agent-Native Proof Gate

Run `vj-math` **before** writing or modifying any VegaJet kernel/runtime code.
All subcommands emit deterministic JSON to stdout (`--pretty` optional) with zero ANSI codes.

## Exit Codes
- `0` — OK / `PROVED`
- `1` — usage / input error
- `2` — `DISPROVED` (Amdahl / bound / dispatch regression / spec-to-code mismatch)
- `3` — `TAMPERED_SPEC` (immutable HW or Model SHA-256 lock mismatch)

## Mandatory Workflow
1. **Discover locked specs:**
   ```bash
   vj-math list
   ```
2. **Inspect baseline & top bottlenecks:**
   ```bash
   vj-math inspect --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 --workload all
   ```
3. **Check exact Amdahl / acceptance targets:**
   ```bash
   vj-math what-if --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 --workload repeat128 --delta-ms -6.5 --accepted 4.8 --target-tok-s 100
   ```
4. **Emit & prove a `proposal.json` (get schema via `vj-math schema`, pipe via `--proposal -`):**
   ```bash
   vj-math prove --hw 3x_mi50_gfx906 --model ds41_giga_fitq_tp3 --proposal proposal.json
   ```
   Proceed to code **only** if exit code is `0` (`PROVED`).
5. **1:1 spec-to-code gate after compiling:**
   ```bash
   vj-math verify-code --proposal proposal.json --actual-vgpr N --actual-spills S --actual-dispatches D --actual-grid G --actual-text-bytes B
   ```

## Rules
- Never bypass exit code `2` or `3`.
- Never edit locked HW/Model spec files to make a proposal pass.
- Reject proposals that claim single-kernel speedups above the Amdahl ceiling or add uncompensated dispatches.
