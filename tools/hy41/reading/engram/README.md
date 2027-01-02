# R01 — native CPU Engram I/O, 1229

**Keep off.** No reduction for the five sampled ordinary windows. A is the patched source with the macro absent. B compiles `core/hy41_uring.hpp` with `-DVJ_HY41_R01=1` (use consistently across a build). `r01.patch` changes only that header. Absent and explicit zero both preprocess identically to the original header. Remove the define and rebuild, or `patch --batch --fuzz=0 -R -p1 < "$lane/r01.patch"` inside the disposable source. Exact reverse/cmp and reapplication tested. No installed files changed.

## Reproduction

```bash
base=$DEV_BULK/builds/hy41/cert-1229-1229
lane=$DEV_PROJECTS/vj-hy41-cert-1229/tools/hy41/reading/engram
# Recorded run used $base/engram/proof. Always use a new directory.
cd "$(mktemp -d "$base/engram/proof.XXXXXXXX")"
"$DEV_PROJECTS/hy41-flash/long-context-plan/../heavy.sh" bash "$lane/run.sh" "$base"
sha256sum --quiet -c inputs.sha256 && sha256sum --quiet -c evidence.sha256
```

The driver copies only native source, checks `determinism/pinned.sha256`, applies `raw.patch`, runs `patch_heat.py`, then applies R01. It compiles both engine variants for syntax and links reachable CPU sections of `hy41_prompt.cpp` and the real GGUF reader. `-fno-access-control` is test-only for `Prompt::Impl`, page plans and SQEs. `prepare.py` extracts native `prep_reads` (rows only), `token_at`, `look_up` and per-part decode/copy verbatim, not a second implementation. The harness supplies committed history, input proposals, ordinary host buffers and the `ready/more/wait` driver without device calls. Token IDs come from the native tree's Python tokenizer over repository prose and C++ source. Seeds select fixed contiguous windows and matched positions; they are not context lengths. The first three `assets.json` file identities are stat-checked before every process and after the last, not rehashed. All model descriptors are read-only. No payloads saved. Logs, extracted source, token IDs, binaries, input and evidence hashes are in the output directory.

## Native path and ownership

* `core/hy41_loader.hpp` reads metadata from part 1. `core/hy41_step.hpp::engram_ids` maps the current token and two predecessors (pad before start), eight bigram and eight trigram heads per layer 1/11/21/31. Part 2 `per_layer_token_embd.weight` is type 20, 660006416 × 96 IQ4_NL values; offset `192 + 54*id`. Each row has three 18-byte blocks. `decode_engram` produces 96 FP32 values in original low/high nibble order. The GGUF header reader does not load the tensor payload.
* `tools/hy41_prompt.cpp::read_rows` queues one Q8 embedding then 64 packed Engram rows per token, including padding. `core/hy41_rows.hpp::RowReader` **already groups** by fd/start page, sorts, extends to the longest span, scatters into token/layer/head slots, then waits before decode. It used io_uring QD128 here (pread fallback not exercised). The existing prompt futures already overlap one next tile into alternate buffers and join before staging reuse. No second prefetcher. Prompt owns separate direct descriptors; reads finish before `Prompt` closes them. Reader destruction joins workers and releases its mappings.
* `tools/hy41_engine.cpp::prep_reads` handles single-token pending input. `tools/hy41_engine_rows.inc` hashes committed and proposed tokens, then queues layer → token → head and scatters to token → layer → head. `@soon` can delay lookup until after layer 0. `@ram` takes precedence: for layer 1 prefetch first/last bytes, then memcpy 54 bytes after planning. Native CPU replay `VJ_HY41_RAM_MAP=1` maps only the layer-1 range of **part 2** read-only/shared, not the prefix copy; no 8.9 GB anonymous allocation. Test uses MADV_RANDOM. Otherwise `@two` uses `TableCopy::pick` mask 0xEEEE on layer 1 only. `layer1-prefix.bin` is 8909697024 bytes at identical file offsets, covering 164994380 rows including header and alignment; native open checks device, extent and 256 sampled pages. Every returned row was independently checked against the source. Copy fd and RAM mapping have RAII close/unmap; raw engine descriptors are process-lived. The proof explicitly closes its descriptors after draining.
* Unlike `RowReader`, `core/hy41_uring.hpp::RowRing` submitted one SQE per logical row. B groups by full fd, 4 KiB **start** page and release group, preserves first occurrence, and grows the request to 8 KiB for a straddler. Not a union of overlapping extents. At most 256 requests, 512 temporary 16-bit slots and 256 owned 16-bit links. One completion scatters all members from its leader buffer, checking each length before copying. Only then decrement physical group and outstanding counts. No cached data, extra threads or speculative lifetimes. `start` copies descriptors; output storage must survive its group. No reuse while busy. `more(4)` still submits up to four physical reads. `@two` holds later groups behind layer 1. `wait(part)` precedes decode and release; pending cancellation drains. Destructor tries to drain before unmapping/closing and retains page storage if still outstanding. Native error/timeout policy unchanged.

## Evidence (`engram/proof/run.log`, `blocks.log`, individual logs)

Five randomized bracketing blocks, 15 fresh processes. Host B/A is lookup/submission + wait + decode for source, prefix and mapped modes combined, excluding reference reads, prompt, setup, and stress. Average the two bracketing times before dividing. Wait includes incremental submission and polling, not device service time. No cache eviction; prompt and buffered `pread` checks warm pages before mapped replay. Faults are process-wide. SQEs and lengths are observed submission requests, not measured physical drive traffic.

| Seed | Order | Host B/A | Digest of ordered IDs, packed and decoded rows |
|---:|:---:|---:|---|
|1229|ABA|1.00254|6f2828e61a0b6cb4|
|2633|ABA|0.99903|a9a4d62f44d27cf1|
|3497|ABA|0.97152|c1f122a0d8def50e|
|65536|BAB|1.00404|8a1d130384fba25d|
|190464|BAB|1.00147|72f856a63266c2ea|

* All 332160 logical rows across runs passed direct per-row packed and FP32 bit comparisons, not just digest equality. Prompt tiles 64 and 128 (including history and 19 padded positions), widths 1–4 with proposed rows excluded from committed history. Checked offsets, destinations, group and first-seen SQE order. Additional tests: mixed fd/fence, shorter request before straddler, delayed group, busy rejection, EOF short read, failed drain then reuse, 256-way fanout and over-depth rejection.
* Once per seed, prompt already reduced 61440 Engram requests to 49809 start-page requests. Each ordinary run: 9600 rows of which 800 mapped, 600 via copy, **8800 → 8800 SQEs**, identical requested bytes A/B. Repeated-trigram stress only: 256 → 64 SQEs. Median host B/A 1.00147, 10000 whole-block bootstrap 95% interval [0.97152, 1.00404]. No speed claim. Max RSS 20700 KiB, 0 major faults in measured blocks.
* `tests/test_hy41_row_decode.cpp`: 63488 finite scales, zero differences. `tools/hy41/reading/test_reading.cpp` passed separately as fixture regression only. No full model inference, actual draft generation, hidden-state/logit/greedy parity, device execution, cold-storage benchmark or deployment tested. Exactness stops at the host Engram inputs.
