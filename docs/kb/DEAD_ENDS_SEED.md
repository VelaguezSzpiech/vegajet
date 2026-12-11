# Dead ends

- Odd-256-byte padding on aligned weight rows cost 6–9% in the [read probe](../qwen4_deep_telemetry_audit.md#2-platform-read-only-probes).
- Direct BAR0 epilogue push cost 0.05–0.21 ms; two rows per workgroup for `hc_down` cost 0.11 ms in the [reverted experiments](../archive/plan/UNIVERSAL_SPEED_OF_LIGHT_PLAN.md).
- Aligning to multiples of 64 was not the root cause of the parity/fault incident ([HYP-001](../plan/STATUS.md#refuted-hypotheses)).
- Don't repeat blanket barrier L1 flushes or inter-launch synchronous waits as a determinism fix; see the [raw decode runbook](../archive/AUTONOMOUS_RUNBOOK.md#never-do-closed-by-measurement).
- Keep AQL queue memory in kernel-owned GTT BOs; USERPTR caused CPF faults. The [CLI reference](../../release/docs/CLI_REFERENCE.md) documents the universal engine's refusal of the experimental `VEGAJET_QUEUE_USERPTR` option.
