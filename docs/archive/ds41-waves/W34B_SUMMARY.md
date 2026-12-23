# W34B offline handoff

- `vegajet serve <pack-dir> --tp 3` now uses DS4.1 pack bring-up and the VM instead of opening the directory as GGUF. It applies the promoted defaults before lowering, loads the pack/source tokenizer, and passes the existing Engram discovery result to the VM. Native chat renders DSML schemas, tool calls and results, with template control tokens kept separate from literal user/tool text. OpenAI streaming and non-streaming tests cover spaced DSML, reasoning, forced tool continuations, and no leaked markup.
- Prefill bugs found: `FUSE_QKV` emitted a standalone dual GEMV that the fast-prefill allowlist refused, and enabling fast prefill suppressed `HC_MEGA` in both lowering and binding even on the serial fallback. The fix admits the existing dual launcher and keeps the promoted HC boundary kernel. Dense GEMM requires compact activation/output token strides; TP3 slicing does not guarantee them. The real-pack CPU replay rejected a mixed 107/115-packet schedule in all-rank preflight. The dispatch decision now falls back on all ranks if any rank needs strided M=1 launches. `wo_a` W4 V2 batches with its original per-rank input offset, the physical output stride and a token grid dimension. BAR0 synchronization, epoch patching and preflight checks were not weakened; no code objects changed.

## Evidence

- CPU-release `vegajet` and targeted tests built with the required compile environment. Tier 2 and CTest passed all 10 selected cases: defaults, both tool parsers, server tools, serve CLI, pack init, prefill safety, sharded attention, HC Mega V2 and W4 OLORA V2. Privacy audit passed.
- Env-cleared Recipe D `serve --tp 3 --dry-run` opened the 40-layer pack and tokenizer (BOS=0/EOS=1), with sharded attention and HC Mega on and fast prefill off. A second dry run verified the `VJ_ENGRAM_HASH_TABLES` discovery path.
- `test_ds41_prefill_safety --promoted "$VJ_DS41_PACK"` bound Recipe D layers 0 and 1 on a CPU mock with Engram disabled, and accepted the M=5 schedule (345 packets across three rank submissions). It checks the rank-local W4 V2 batch descriptors against the M=1 descriptor address/stride layout and checks the dual and HC Mega launches. The CPU OLORA oracle compares a padded, nonzero-group-offset M=5 launch against five scalar launches. The existing synthetic end-to-end hidden-state parity case still passes. These are not end-to-end numerical or generated-token parity for the promoted production model.

## Coordinator follow-up

- The deployed pack and its manifest source currently lack `engram_hash_tables.bin`. Install the matching sidecar beside one of them for zero-env live startup. Serve reports this before device attachment rather than silently dropping Engram.
- On the 3× MI50 rig, verify live startup and compare greedy token IDs/logits with fast prefill off/on, including a partial chunk tail, window rollover, and an Engram-enabled prompt. Keep `VJ_DS41_FAST_PREFILL` off by default until that passes.
- No GPU/device access or model-mount writes were performed.
