# Spec 00: Hy4-Flash TP=3 raw M=1 attestation (2026-12-11)

Commits: `1f18c66` (one metadata-driven native K unit for the planner, the upload slice check and the sub4 group,
fail-closed zero-width / misaligned K slices, `test_vm_k_unit`) and `e947fc3` (IQ-typed routed experts keep the
lossless `VJ_IQ_PACKED` in fast DOT8 mode whenever it fits; `VEGAJET_FORCE_Q2_DOT8=1` is the explicit lossy opt-in
reserved for spec 02). Gates: Tier 0 PASS, Tier 2 PASS (334/334), independent reviewer ACCEPT.

## Live evidence (TP=3, `VEGAJET_MTP_K=0`, no cascade / tree spec, gpuq + `tools/rig_queue.sh`)

| Check | Result |
| :--- | :--- |
| Hy4-Flash attach | was refused (`sub4 repack ... group64/128`); now attaches |
| Hy4-Flash 16-token fibonacci vs libllama golden | **16/16 strict**, repeat run token-identical |
| Same run under the old lossy `VJ_Q2_DOT8` experts | 10/16 (first divergence at step 4), hence `e947fc3` |
| Qwen4-35B-A3B base vs candidate | 16/16 identical (7.9 vs 7.8 ms/token) |
| Rig health | TMem 43-48 C, 0 UE / 0 DE on every card, every window |

Hy4-Flash raw M=1 baseline (lossless experts): load + upload 84.6 s (287 s with the CPU sub4 repack);
decode 105.0 ms/token (9.5 tok/s, 16 tokens, 5-token prompt), 103.2 ms/token (9.69 tok/s, 64 tokens, X-Ray),
84.7 ms/token (11.8 tok/s, 8 tokens, 1-token raw prompt). 294 dispatches per token; token mixer replicated.

`VJ_VM_OP_PROFILE=1` first decode step (in-VM GPU ms, sum ~48 of ~85): Other 14.3, Norm/HC/Q 13.0, GemvQ8 10.7,
ArTile 3.8, GridBar 3.5, RouterTopK 2.3, MoeComb 0.3, ActMul 0.2. The IQ expert GEMVs run as separate
`vj_vm_moe_iq` dispatches outside the VM program (GemvSub4/IQ bucket 0.0), so ~37 ms/token is unattributed.
`tools/vj_xray.py` emits no phase records for raw M=1 (only speculative verify is instrumented).

## Blocked / deferred

- DeepSeek-V4-Flash cross-check: blocked (model volume unmounted; stable IQ2 link dangling).
- ERNIE-5.5-Flash cross-check: blocked (the IQ2_XXS GGUF does not match the ernie5-flash tensor map:
  74 missing, 168 misshapen, 1030 unexpected; base and candidate refuse it identically).
- 129-token golden: deferred by the owner; parity uses the 16-token reference.
- Qwen3.8-Flash-Next (`test_universal_e2e`, baseline xfail): its 640-wide FF at TP=2/3 cannot give every rank a
  whole 256-column IQ K unit; the engine now refuses the zero-width slice instead of uploading whole rows twice.
