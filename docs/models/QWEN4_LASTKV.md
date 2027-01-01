# Qwen4 LastKV Preview: experimental MI50 swarm port

**Status: offline-tested draft, not a qualified service or a drop-in replacement for the fleet.** First target: 16 independent, fully occupied 250,000-token chats with all mutable model state and experts on GPU. Try 500,000 only if the previous stage passes. The target is ≥60 decode tokens/s on **each** chat, not aggregate throughput. No gfx906 hardware run, end-to-end logits, port speed, or power measurement is claimed.

## Model identity and cache ownership

- [Pinned adapted checkpoint](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview/tree/5df689782af137ea79f0919e1dd082a6ef149378) and [upstream implementation/fixtures](https://github.com/Zefan-Cai/LastKV/tree/ea44dc35181b90c49c932cda01445069606149a3). Only 10/33 adapted backbone files match the original checkpoint by SHA. Do **not** substitute a fleet GGUF or apply the adapter to ordinary Qwen4.
- The config and 1,466-name index include 31 MTP tensors. MTP is present in the converted model but **disabled** on the experimental service; its allocated cache is still counted. The separate adapter file contains 17 tensors: use 10 trained inputs per row for all nine consumers, not the legacy alpha/low variants. Verify the 33 shard IDs, metadata and adapter before conversion. Retain the source model license; no model weights are distributed here.
- Physical donor L27 keeps both historical GQA heads on ranks 0 and 2. Consumers L3/7/11/15/19/23/31/35/39 retain their own sink (1,024) and ring. Source is per selected token: own if in sink or less than 2,048 positions behind the query; donor at distance ≥2,048 outside sink. First such position: q=3072, k=1024. This does **not** restart on a chunk boundary. Forward own cached positions retain absolute RoPE positions. Larger ring accommodates batched writes; this path does not compress ten independent QSA indexes or 30 GDN states.
- The consumer uses trained cross-head RoPE/NoPE maps, dynamic query and output adapters, joint softmax over local **and** historical tokens, trained V mixing, then the native quantized output/projection path. A donor-copy substitution or separate softmaxes are not equivalent. Earlier consumers can only request donor history from completed batches; native batch size is below the local horizon.
- Separate binary and code-object directory; tag-matched trunk **and PLE** GGUF, sidecar payload digest, split TP3, ordinary rank placement and K8/V4 required. Shared index, speculative replay, prefix snapshots, cache parking/migration and turbo paths are excluded from this first experiment. Independent cold sessions and ordinary within-request decode only. Static PLE on host is intentional; mutable KV and expert offload are not. CPU-side token IDs/launch descriptors are not KV. Per-queue allocation guard and startup preflight are not a replacement for measured device peaks, driver scratch and allocation provenance.

## Reproduce in order

1. Read the [long-selector/conversion guide](QWEN4_LONG_QSA.md). Obtain the pinned adapted checkpoint locally and exact llama.cpp revision specified there. Do not copy model artifacts or prompts into a PR.
2. **Offline preparation** (no devices, no installed server changes):
   ```sh
   python3 -m tools.q4.lastkv.convert --checkpoint CHECKPOINT --llama LLAMA_CHECKOUT --out PACK
   # Only when the full adapted checkpoint and >=210 GiB disk scratch are present:
   python3 -m tools.q4.lastkv.convert --checkpoint CHECKPOINT --llama LLAMA_CHECKOUT --out PACK --execute
   python3 -m tools.q4.lastkv.prepare CHECKPOINT trained-adapter.safetensors --verify-backbone
   python3 -m tools.q4.lastkv.parity --backend cpu --case3 UPSTREAM/tests/golden_parity/case3_xhdual_qwen4_1kv.safetensors --sidecar trained-adapter.safetensors
   python3 -m tools.q4.lastkv.parity --backend emu --sidecar trained-adapter.safetensors
   python3 -m unittest discover -s tests -p 'test_vj_q4_lastkv*.py'
   cmake -S . -B build/q4-long-offline -DVEGAJET_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
   cmake --build build/q4-long-offline --target test_q4_long_qsa_emu test_q4_lastkv_integrated_emu
   ctest --test-dir build/q4-long-offline -R 'test_q4_(long_qsa|lastkv_integrated)_emu' --output-on-failure
   ```
3. Build the two long-QSA targets and run **unchanged** gfx906 ISA/resource gates as described in the selector guide. Stop on any gate failure; do not allow flat loads, spills or new code-object exceptions just to qualify. Build dependencies include libcrypto development headers. On the local rig, form a one-chat command without starting it:
   ```sh
   python3 -m tools.q4.lastkv.launch --build build/q4-long --pack PACK --sidecar trained-adapter.safetensors --ctx 8192 --chats 1 --verify
   ```
   Only in an authorized hardware window, add `--execute` to acquire the existing exclusive queue lease. Start with one cold chat, adapted-reference token/logit/RoPE/ring parity and strict thermal checks. Then qualify aged independent sessions. Raw debug mode is not evidence that cached turns, drafts, or promotion work.
4. Use the [qualification matrix](QWEN4_LASTKV_QUALIFICATION_MATRIX.md) to compare stock 16×118K against adapted 16×128K/250K/500K. It rejects missing per-card telemetry, lack of actual simultaneous decoding, spill, insufficient quality or any chat below threshold. Pending gates stay pending rather than silently filling unavailable fields.

## Experiment ledger

| Evidence | Outcome / limitation |
|---|---|
| Pinned metadata and actual sidecar | Verified all source adapter bytes (156,913,460) and 142,156,800 packed trained bytes. Did not fetch the ~114 GB backbone; real conversion and full logits remain local. The converter's structural contract has 912 names/shapes. |
| Independent oracle and real consumer | Publisher 52-query toy case: native F32 max absolute error 1.20e-7. All nine real trained rows with independent synthetic Q/K/V: native F32 max 4.70e-7. Engine wave64 batched K8/V4 source including quantized output: max 6.06e-5 against independently quantized reference. These are operator tests, not measured language-model accuracy. |
| Existing engine emulator | Real selectors: 54/54 CPU comparisons to 524,288 tokens, with full-epoch high block IDs. Packed writer: byte-for-byte dense vs ring K/V over sink, wrap, two SIDs and two heads, with absolute RoPE and canaries. Separate integrated four-donor/two-local probe at position 250,001, second chat slot: 256/256 channels agree within 1e-4. |
| Existing VegaJet baseline | Q4 CPU reference passed quantization, PLE reset, QSA selection and MTP rollback on its stock fixture (not LastKV MTP). Existing Iron Rule TP3 plan has no measured LastKV/long-concurrency speed baseline. Stock 16-chat short-context results are not 16×250K results. |
| Capacity estimate | Projected caches R0/R1/R2 at 16×250K: 6.74/1.94/6.74 GiB; 16×500K: 12.61/3.17/12.61 GiB. See selector guide for stock proxy, exclusions and headroom. Unknown allocator/driver overhead and actual adapted weights matter. |
| Unresolved | Full checkpoint conversion; actual strict code-object resource/ISA gate; tuned performance; end-to-end adapted quality, device high-water, hardware thermals and concurrent throughput. Serial normalizer/reference-like math may be too slow. No MTP, cached-turn/APC or host parking support on this path. Human review/signoff required. |

Next experiment: if the strict offline ROCm build succeeds, qualify single-chat 8K logits against the adapted reference **before** spending a multi-hour swarm window. Record the first mismatching token/layer or failed gate with revision and input identity. Do not merge or deploy on operator parity alone.
