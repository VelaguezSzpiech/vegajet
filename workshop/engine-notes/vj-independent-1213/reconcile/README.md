# Genesis | Pilot vs native M=1 • December 14, 2026 CET

**Partial reconciliation.** No new GPU runs by this investigator. Five archived X-Ray captures, 11 accepted sweep logs and direct GGUF CPU component checks. Raw evidence roots: `NEON=/srv/dev-bulk/builds/vj-raw-1212-230606/continuation24/neon`, `G=$NEON/genesis-exp`. Archived logs are not build attestations. No modifications to the controller, queue, engine or GPU. The working engine changed after Pass 19. `hsaco/bak-pass19` contains five objects, including the three straight kernels, not a complete frozen executable. The GPUQ monitor was back up and other experiments were using the rig. The experimental judge still sends SIGKILL after its drain interval (`src/tools/vj_judge_rig.py:294`). No independent clearance for that path; no forced release or direct pilot run.

## Is it a VM?

Yes as host infrastructure; no as a description of the hot device code. `G/src/core/vm_engine.cpp:1647` prints a fixed label; 3260–3301 chooses the real symbols and records them. 4920–4987 separately matches further replacements, so the Pass 21 message `matched 1/171` does not mean only one specialization. 6720–6727 submits a list per rank then waits; 10382 rings the doorbell for the batch. Diagnostic shape samples instead wait per dispatch (6651–6671). Pass 21a explicitly logs 78 chain boundaries. No evidence that this later opt-in ran in Pass 19.

`G/runs/xray-pass15-buckets/xray_raw.jsonl`: the three ranks agree in both samples, steps 1 and 9. Slot zero is the launch, not its individual opcode records. 13 other steps report a median 15.704 ms wall, 0.578 ms host pre, 15.012 ms GPU interval and 0.055 ms post (independent medians). The 16 emitted IDs match the Pass 19 Extreme prefix. Different revisions; no Pass 19 launch-level capture found. Pass 8, 10, 11 and 15 have 41, 123, 165 and 165 specialized launches respectively. This is stronger evidence than the label but not a causal speedup series.

| Pass 15 launch family | Count/rank | Mean summed serialized TP host intervals, ms |
|---|---:|---:|
| Straight MLA |42|6.619|
| Straight pre-FFN |41|3.374|
| Fused IQ experts |41|3.835|
| Straight post-FFN |41|2.128|
| Generic Engram |4|0.460|
| Generic FFN |1|0.183|
| Generic attention/head family |1|0.371|

**Do not subtract those times from Pass 19.** One timing record per TP launch on rank 0. Total measured dispatch intervals average 16.971 ms; serialized wall is 30.014 and 27.678 ms including diagnostics. Specialized intervals represent 94.0% of those dispatch intervals, not a measured percentage of normal wall time. The four families implement most of the intended structure; intermediates, synchronization and generic fallbacks remain. No proof of minimum traffic. The pilot itself schedules 291 kernels per rank (42 × 3 + 41 × 4 + head), more than the native trace.

## Differential evidence by stage

0. `genesis23-run/genesis_unified_3gpu.hip:426–465` measures fixed graph replays. 7.71 ms is the historical mixed proxy, not a decoding lower bound. Four rotating slabs, literal scales and no token output. 72 packed vectors × four dot8s process 2,304 instead of 3,072 components in the Q3 branch (lines 39–58). The updated BF16 score loop does cover all 3,072 dimensions, correcting the older ablation, but the result is never consumed.
1. Read both local GGUF headers and verified all 123 expert matrices and real layouts. Embedding fixture uses four IDs from the saved completion, **not** captured hidden state.
2. Pilot lines 166–205 consume four masked values per 16 bytes rather than unpacking IQ grids, signs and scales. The three-rank raw proxy executes 3 × 41 × 16 × 4 × (25352 + 15742) = 323,491,968 scalar weight products. Checkpoint logical gate/up/down work is 41 × 16 × 3 × 1536² = 4,643,094,528, counted once model-wide. 14.35× difference in scalar work, not GPU instructions or latency. 960 written vs 8,192 intermediate slots addressed; 7,232 missing. CPU replay decoded 113,246,208 real layer-1 IQ weights via native `iq_weight` with sampled FP64 down checks.
3. Selected actual top-16 using sigmoid plus bias, normalized unmodified weights. Forcing one different expert changed all 1,536 mixed components. Pilot scores have no consumer (`:448–450`).
4. One-head latent attention with real Q/K/V matrices, normalized probabilities and sink; checked projection placement. The unnormalized proxy differed. No RoPE, index selection, cache advancement or full multi-head parity in this slice.
5. Connected Engram stream, one head contribution, router, selected experts, shared branch and output projection in a CPU fixture. Not a complete HC layer or full autoregressive path.
6. CPU 2×2 fixed-score experiment: central vs three-way top-16, separate vs concatenated reductions. Four identical digests. Omitted-rank control rejected. Reordering the routed-up projection into the shared sum changed 1,074 of 3,072 FP32 components. Not a measured physical collective. Pilot reduction outputs are not consumed.
7. Hashed actual history into 16 Q4_0 Engram rows for block 1, decoded and gated, scored all 120,832 output rows and compared global vs partitioned argmax on the fixture. The pilot schedules 47,080 proxy rows per rank and no output selection, so it also does some extra work.
8–9. Full generation verified only at saved-log level. No fresh matched layer swaps, GPU profiles or new A/B/A. Pilot and engine differ in precision, data, context and architecture. No unique additive time split is supported. Preserve unmeasured entries as unknown.

## Timing correction

`src/core/vm_engine.cpp:9602–9608,9684–9696,10108,10176` obtains first ID during prefill and stops before stepping on the final emission. `src/cli/universal_cmd.cpp:402–409` uses all emitted IDs as numerator. All five X-Ray captures show 16 emitted / 15 steps. For fixed 48 completions with no speculation, use 47 timed transitions for inter-token throughput. This includes host work, not isolated kernel time. Historical inference from source and logs, not a trace of that binary. Warm runs 1 and 2, exclude run 0.

| Arm | Decode ms | Adjusted ms/step | Steps/s | First difference vs 19 Extreme |
|---|---|---:|---:|---|
| 19 Extreme |702.3, 702.1|14.940|66.93|—|
| 21a head + chaining label |716.4, 717.2|15.251|65.57|none in 48|
| 21b KV W4 label |685.4, 685.1|14.580|68.59|7|

Not isolated interventions. Prompt lengths match, input ID identity and loaded object hashes not bound. 21c separately reports all ranks falling back to serial prefill at op 56 (`EngramDesc.x`). The nominal 6.92 ms gap becomes 7.230 ms per real step minus one proxy replay. Neither is recoverable headroom by definition.

**Next controlled measurement:** freeze executable, flags, objects, input IDs and intermediate captures. Compare real MLA and IQ operators against frozen-input replays on the same backend before changing scheduling. Require complete outputs and perturbation controls. Profile separately from throughput; toggle chaining independently from the head, then both, with chronological flanking controls. Never run uninitialized pilot buffers as a reference.

## Reproduce CPU analysis on this machine

Set `NEON` as above, use this folder as cwd. Requires Python, NumPy, g++ and original local data. No model weights included. If files changed compare hashes in reconcile.json. Keys ending in `_us` inside `normal_medians_ms` name the source columns; values have been converted to ms.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -shared -fPIC -std=c++20 -O3 -I"$NEON/genesis-exp/src" decode.cpp -o decode.so
python3 -B slice.py
python3 -B contrast.py
python3 -B reconcile.py
```
