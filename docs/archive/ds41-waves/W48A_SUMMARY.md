# W48A — DS4.1 raw M=1 host MRI and opt-in replay

## Run on the rig (coordinator only)

- Baseline: set `VJ_DS41_RAW_HOST_MRI=1`, leave `VJ_DS41_RAW_ZERO_HOST` unset, and keep the normal raw decode/replay configuration. Run the same prompt and output length with `VJ_DS41_RAW_ZERO_HOST=1`. Keep other diagnostic/sync flags off for this comparison. Rearm in a fresh process for each arm.
- `[ds41-raw-mri]` reports exclusive host-wall buckets. `engram_ms` includes the token-time prefetch request and foreground joins/decodes (the I/O can overlap the GPU). `upload_ms` includes staging and any synchronous upload waits; `gpu_wait_ms` is host time blocked waiting for completion, not the full GPU timeline. `prep_ms` is residual host time, including per-step checks/patches and sequence setup at position 0. `upload_calls` counts logical writes (including one pinned Q8 row write); `upload_bytes` counts payload staged by the host, including staged copy records, **not** per-GPU PCIe reads or sequence-reset traffic. `reuse=1` means every observed prebaked rank/slice reused its template; `zero_host=1` confirms that the new branch was active. Printing and the extra clock reads are opt-in.
- Compare model token IDs exactly before timing. Use the steady-state positions after the first replay fill; watch for `zero_host=0`, `reuse=0`, or `ok=0`. Measure throughput with MRI disabled after collecting host buckets. No live timings, throughput improvement, or real-model parity are claimed in this offline lane.

## What the opt-in removes

| Hot operation | Opt-in raw path |
| --- | --- |
| Decode and replicate FP32 embedding, zero residual | Stage one source Q8_0 row in mapped coherent memory. The existing verify Q8 seed writes the same FP32 x / zero residual / HC images on each rank. Non-finite scale rows, unsupported layouts, unmapped embeddings, position 0, and diagnostics retain the legacy path. |
| Per-destination position, epoch, and input copies | Persistent `StepUploads` lists; input copy participates in the same AQL slice as its consumers, without a separate upload fence/wait. The by-value positions and live BAR0 epochs remain guarded. |
| Engram joins before trunk dispatch | Prefer T0 and start it in `begin()` on token arrival. Split on the first launch of each injecting layer, join that layer while the prefix runs, then stage its rows into the next slice. The recycle waits at the slice boundaries stay in place; there is no separate Engram upload submission. If T0 is unavailable, the synchronous gather can still feed a single replay. |
| Build and resolve packet specs per decode | Persistent per-slice specs and disjoint high-slot prebaked templates, with changed kernarg dwords patched from the host shadow. First use, changed copy geometry, and cache invalidation/eviction can rebuild a template. All ranks are staged before any slice doorbell. |
| Synchronous `IoBlock` download after the head | A final `kfd_step_inputs` gather copies only the 8-byte ID/logit and the mandatory 4-byte status to pinned coherent memory. The host reads them after the existing SYSTEM completion; there is no extra readback wait. Error and host argmax fallbacks are retained. |

## Offline verification

- Focused build and CTest passed: raw zero-host, verify zero-host, DS4.1 AQL fences, KFD fast replay, queue startup, and VRAM AQL ring (6/6). `bash tools/privacy_audit.sh` passed.
- `test_ds41_raw_zero_host_cpu` compares the CPU Q8 kernel reference against the legacy decoder bit-for-bit (including signed zero and half subnormals), checks synthetic HC/residual inputs and argmax ID/logit, and rejects deliberately corrupted input/output. Its synthetic TP=3 x/res/HC seed records 9 writes / 368,640 bytes vs 1 write / 5,440 bytes. Separately, it drives the real KFD host replay implementation against in-memory rings: two independent slices hit reuse after warmup, kernarg patching survives ring wrap, and a rejected second rank publishes no first-rank doorbell.
- Scope: the test verifies the seed/gather contracts and host replay mechanics, not GPU instruction execution, real-model token parity, T0 overlap on a live queue, or the end-to-end upload delta. The build directory is `build_w48a` (`MAKEFLAGS=-j2`), locally excluded. No `.hip` or `.hsaco` changed, so there was no new code object to strict-gate. No GPU access was used.
