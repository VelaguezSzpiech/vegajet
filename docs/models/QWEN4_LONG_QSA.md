# Qwen4 long-context selector: isolated qualification build

This is a sparse **index and transport** change. It is not a switch for the trained LastKV model, does not remove consumer caches by itself, and does not qualify 16 sessions at any speed. The installed launcher, standard code-object ABI, and standard server limit are unchanged.

## CPU gates exercised

From a clean source checkout, no GPU:
```sh
cmake -S . -B build/q4-long-offline -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/q4-long-offline --target test_q4_stock_qsa_emu test_q4_long_qsa_emu
ctest --test-dir build/q4-long-offline -R '^test_q4_(stock|long)_qsa_emu$' --output-on-failure
python3 -B -m unittest discover -s tests -p test_vj_q4_lastkv_capacity.py
tools/iron_rule/iron-rule inspect --hw 3x_mi50_gfx906 --model qwen4_35b_a3b_udq4kxl_tp3 --workload all
```

- VegaJet's Q4 SIMT emulator compares all three actual selectors to a stable CPU oracle. The stock 262,144-token ABI has 60 comparisons; the isolated 524,288-token ABI has 96. Four distributions include all-equal, outside fast range, peaked and close-bit ties. Cases straddle 131,072 and 262,144, exercise the final page and a second SID, and check guard words. Both peer encodings round-trip the complete epoch; a stale receive fails.
- This is not a timing simulator. The sealed Iron Rule TP3 plan verifies the weights-only byte estimates, but returns `NO_MEASURED_BASELINE` for Qwen4 TP3. It cannot certify throughput or a percentage probability of success. In [recorded stock results](QWEN4.md), 16 short chats reached 895 **aggregate** tok/s; an earlier 30,920-token prefill paused for heat. Neither is a measurement of LastKV at 16 × long context.
- Inspect the [existing telemetry audit](../qwen4_deep_telemetry_audit.md) before profiling. Its early Qwen pipeline hit a dispatch limit even when below the bandwidth roofline; timing instrumentation could itself exceed the batch limit. Record an uninstrumented control using the *same* binary/weights/thermal policy, and never project hardware speed from CPU timings.

## Hardware gate still required

Compile **outside the live installation** on a machine with the supported gfx906 ROCm compiler (building and ISA/occupancy checks do not need a GPU). Start with an empty output directory; keep standard and long builds separate.

```sh
VJ_Q4_LONG_QSA=1 sh tools/q4/build_q4.sh build/q4-long
VJ_Q4_LONG_QSA=1 sh tools/q4/build_serve.sh build/q4-long
```

The build still runs VegaJet's strict code-object gate; a failure blocks GPU use. The [requalification ledger](QWEN4_LASTKV.md#workshop-requalification-2027-01-02) reports actual per-symbol gate results for the changed compiled modules; the complete supported deployment pack is still required. Only this experimental binary accepts `--experimental-long-qsa --max-ctx N` up to 524288. The ordinary service wrapper now defaults to 16 chats and caps context at 262144. Do not deploy this build as `current` or change the thermal/queue policy. For local qualification use the rig queue and an isolated service; use unique independent prompts and disable parking/reuse for residency tests. Require a verified model ID/weights and runtime cache layout; do not identify a stock or abliterated GGUF as adapted LastKV.

The longer geometry uses 131072 four-token blocks per score row. This fits the existing scratch allocation of 16 heads × 32 parts × 256 fp32 entries per row; the selector scans contiguous ID ranges and preserves ascending IDs with lower-ID tie breaks. Cross-rank selection now uses one 32-bit ID + one 32-bit epoch per 64-bit cell (512 cells/row), not two truncated IDs. The affected code objects export distinct entry points to reject mixed ABIs, and the long runtime refuses legacy sparse selection, unpacked or unaligned long contexts. The per-token selection budget stays 2048; only the number of candidate blocks grows.

## Prospective memory (not admission)

`python3 tools/q4/lastkv_capacity.py` projects decimal 250000/500000 tokens at 16 independent sessions. K8V4 stores 260-byte K + 144-byte V per head. The certified split assigns one head to rank 0 and one to rank 2; rank 1 participates in index scans. The proposal mirrors both historical donor heads on each attention rank so cross-head adapters can read both. Nine bounded local consumer windows, all ten independent indexes, the uncompressed-in-length MTP cache, GDN matrices/verify staging, and PLE history are counted. The model uses a conservative extra 2048 local staging rows. The larger PLE token table, not a mutable KV/expert cache, remains on the host.

| Tokens per chat | Stock modeled caches R0 / R1 / R2 (GiB) | LastKV projected caches R0 / R1 / R2 (GiB) | Smallest LastKV rank headroom* |
| --- | --- | --- | --- |
| 250000 | 18.500 / 1.938 / 18.500 | 6.738 / 1.938 / 6.738 | 13.430 GiB |
| 500000 | 36.408 / 3.167 / 36.408 | 12.605 / 3.167 / 12.605 | 7.562 GiB |

\*Uses existing sealed weights-only plan as a **proxy** and subtracts a 512 MiB guard on every card under 30.2 GiB. Headroom is before adapted weight delta, trained adapter, prefix reservations, code objects, allocator and other scratch. Do not divide a single KV total by three. Substitute a verified adapted TP placement with `--weights-plan` and supply additional per-rank bytes using `--other-bytes R0 R1 R2`. No spill or shared-prefix credit; the tool predicts neither fit nor speed. Disabling drafts alone does not remove their physical cache. Target per-chat throughput must be measured after full prompt occupancy, alongside rank high-water VRAM, host mutable cache, correctness and thermal pauses.

### Reproducing model conversion without mixing checkpoints

Use a **local** checkout containing llama.cpp commit `1642219b9d39a152f273ed18627efc509affa075`, Python 3.11+ with its converter dependencies already installed, and a complete local pinned HF snapshot. Print the no-write plan first:

```sh
python3 -m tools.q4.lastkv.convert --checkpoint CHECKPOINT --llama LLAMA_CHECKOUT --out NEW_DIR
```

Add `--execute` when you have at least 210 GiB of **disk** scratch available in the output parent (in addition to the already-downloaded checkpoint), not VRAM or host RAM. This verifies 33 backbone shard hashes, tokenizer inputs, revision-specific metadata and the adapter; it stages only the indexed weights, not the standalone adapter, for llama.cpp. It builds its own CPU-only quantizer at the same commit, rather than trusting a random executable. The converter fuses HC down+inject, QKV+gate, beta+alpha and the MTP input projection, and splits the QSA index projection into separate query/key matrices. The per-layer n-gram table is separated at the end so RAM staging does not read the entire model. The two GGUF outputs share a revision tag; `conversion.json` records their hashes. Independently run the adapter packer.

The contract checks all **912 expected names and shapes**, quantized expert/dense types, trunk/MTP and PLE layout. Incompatible outputs stop before publication. The 4 conversion tests cover physical GGUF split/copy, float normalization, model substitution refusal, shape/type errors and plan-only behavior. The full checkpoint conversion, end-to-end inference and quantization quality still require local verification.
