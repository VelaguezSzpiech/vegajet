# REPORT.md — async `io_uring` O_DIRECT Engram prefetcher

Deliverables in this directory: `ENGRAM_SPEC.md` (format/math audit), `vj_engram_iouring.hpp` +
`.cpp` (the prefetcher), `vj_engram_pack4.cpp` (optional 4-bit packer), `bench_engram_iouring.cpp`,
`vj_engram_verify.cpp`, `tools/*.py`, `Makefile`.

Everything ran on CPU only, under `nice -n 10`. No GPU device, no ROCm, no `gpuq`. Nothing outside
this directory was written; the only touch of a model volume was **read-only** O_DIRECT reads of an
existing file on `$MNT/ai-active` to measure that device.

---

## 0. Bottom line

| question | answer |
|---|---|
| Are the C++ hash ids identical to `engram.py`? | **Yes — 6048/6048 ids, 0 mismatches**, across prefill, decode, an `M=6` step, pad-blocked n-grams and the image-span `DEAD` mask |
| Is the compressed vocab / prime / multiplier math right? | **Yes** — 99,092 keys, 48 primes re-derived independently, bucket ranges tile each table to the row |
| Does the batched async read work? | **Yes** — one `io_uring` submission per step, kernel DMAs into an aligned pool, every payload byte verified against the file pattern, 0 I/O errors |
| Do 48 random row reads fit inside layer 0 (~150 µs)? | **No.** Needs ≥320 k IOPS; measured 72–101 k on the SATA SSD, 50–94 k on the budget NVMe |
| Do they fit inside layer 0 + layers 2..13 (~1.35 ms) for one token? | **Yes** — `M=1` p99 = 873–917 µs |
| …for an `M=6` DSpark step (288 rows)? | **No.** Needs ≥213 k IOPS; measured ~3.0 ms |
| Can the 4-bit packer halve the footprint? | **Yes** — 202.758 → 104.451 GB, but at relL2 ≈ 0.12, not the 0.02–0.05 the brief assumed (§5) |

The prefetch machinery itself is sound and demonstrably overlapped (§3.3: a 1.2 ms injected compute
window hides 1.2 ms of a 3.46 ms NVMe batch). What is missing is IOPS, and no amount of batching
substitutes for it.

---

## 1. Hash-ID parity proof

`tools/reference_engram.py` does **not** reimplement anything: it imports
`$MNT/e/models-test/deepseek-v4.1-flash-1214/inference/engram.py` and runs the real
`engram.NgramHashState.forward` under torch 2.15.0+cpu, with the real `tokenizer.json` driving the
real `engram.build_compressed_token_map`. It dumps an op script (`build/ref_cases.txt`) plus the id
tensor for each op. `vj_engram_verify` replays that script through `vj::HashPlanner` and compares.

```
== load engram_hash_tables.bin ==
layers=2 cols=24 ngram=4 heads=8 head_dim=256 rows=[384006168,384016682] vocab=129280->99092 row_bytes=264 crc=8603b89d
layer 1: sum(moduli)=384006168 rows=384006168 match=yes  multipliers=76632096046245,4839876093313,35959672319349,73987337458391
layer 14: sum(moduli)=384016682 rows=384016682 match=yes  multipliers=67716810739261,51510806800915,30921347202721,82619226485591
== prime chain re-derivation (Miller-Rabin, same search as find_next_prime) ==
  48 primes over 2 layers, 0 mismatches (start 15999999)
== hash id parity vs engram.py (build/ref_cases.txt) ==
  case                  ops      ids      checked     mismatch result
  prefill_decode         10     2208         2208            0 bit-exact
  pad_blocked             1      384          384            0 bit-exact
  masked_dead             1      384          384            0 bit-exact
  long_prefill            1     3072         3072            0 bit-exact
  total: 6048 ids checked, 0 mismatches
PASS
```

What each case pins down:

* `prefill_decode` — 32-token prefill, then 8 single-token decode steps, then one 6-token chunk.
  This is the case that would fail if the compressed-id cache were not carried across the
  prefill/decode boundary, or if `blocked` were not sticky across lookbacks: 2208 ids, all correct.
* `pad_blocked` — `[2,2,2,1000,1000,1000,1000,5]`, i.e. n-grams that are entirely pad.
* `masked_dead` — `token_mask` false on positions 2 and 5, so `DEAD` must propagate into every
  n-gram that spans them.
* `long_prefill` — 64 tokens in one call, 3072 ids.

Three independent layers of agreement back this up:

1. **token map**: two implementations (`tokenizers` wheel vs pure stdlib `unicodedata`/`re`) produce
   **0 mismatched ids out of 129,280**, and both give 99,092 keys, which is exactly
   `engram_compressed_vocab_size`;
2. **primes**: the C++ verifier re-derives all 48 with its own deterministic Miller-Rabin and the
   same `find_next_prime` walk, then checks they equal the values in the blob (`0 mismatches`);
3. **arithmetic**: `Σ moduli == num_embeddings` for both layers, so every id is in range by
   construction, and the loader rejects any blob where that fails.

`engram_hash_tables.bin` is 519,168 B (2,048 B header + `uint32[129280]` map), crc32 `8603b89d`,
and its loader also verifies that multipliers are odd and that
`token_id · multiplier < 2^63` — the worst case really is 9,223,278,956,977,987,071 against a limit
of 9,223,372,036,854,775,807, a 0.001% margin that makes `int64` and `uint64` arithmetic
interchangeable.

---

## 2. Integration API for Genesis v2

```cpp
#include "vj_engram_iouring.hpp"

vj::HashTables tables;
std::string err;
tables.load("engram_hash_tables.bin", &err);          // mmap + validate, once per process

vj::EngramStreamer streamer;
vj::EngramStreamer::Config cfg;
cfg.queue_depth = 1152;      // >= 48 * n_pos * in-flight batches; see §2.2
cfg.align       = 512;       // 5.6x fewer bytes than 4096, same latency (§3.2)
cfg.verbose     = true;
std::vector<vj::TableSource> src = {
  {"model-00047-of-00048.safetensors", 1,  3072050000ull, 384006168ull, 264},
  {"model-00048-of-00048.safetensors", 14, 3072134120ull, 384016682ull, 264},
};
streamer.open(src, tables, cfg, &err);                 // self-tests the I/O path, prints it
```

Then, once per decode step, before the block loop:

```cpp
uint64_t tk;
streamer.prefetch(input_ids, /*n_pos=*/M, start_pos, token_mask, &tk, &err);
//   ^ returns as soon as the kernel owns the SQEs; layer 1's rows are queued first
for (int layer = 0; layer < 40; ++layer) {
  if (layer == 1 || layer == 14) {
    const size_t slot = (layer == 1) ? 0 : 1;
    streamer.wait(tk, &err);                     // ~0 us if the window was long enough
    for (size_t p = 0; p < M; ++p)
      for (size_t c = 0; c < 24; ++c) {
        const uint8_t* row; size_t len;           // len == 264, fp8 payload then 8 e8m0 scales
        streamer.row(tk, p, slot, c, &row, &len, &err);
        upload_to_vram(dst(p, c), row, len);      // gather-list, no staging copy
      }
    streamer.release(tk);                          // once, after the last consumer of this batch
  }
  run_block(layer);
}
```

Key properties the caller can rely on:

| property | detail |
|---|---|
| ids | `prefetch` derives them internally (bit-exact, §1); `batch_ids(tk)` returns the 48 × n_pos array it used |
| alt entry point | `prefetch_ids(ids, n_pos, &tk, &err)` when the hashes are already cached |
| zero copy | rows are returned **in place** inside the registered pool; `row()` gives a pointer 264 bytes into an aligned window, `copy_rows()` exists only for callers that insist |
| error discipline | completions are checked, not just counted: negative results and short reads bump `stats.io_errors` and make `wait()` fail with the errno, so a silently mis-read table cannot reach the model |
| dedupe | identical `(layer,row)` pairs inside one batch share one read, which is what happens to repeated contexts |
| fallbacks | `io_uring(O_DIRECT,READ_FIXED)` → `io_uring(O_DIRECT,READ)` → `io_uring(buffered)` → `preadv(O_DIRECT)` → `preadv(buffered)`, each gated by a real self-test read; `io_path()` reports the winner |
| 4-bit tables | pass `row_bytes = 136`, `packed4 = true`; the streamer is layout-agnostic |

### 2.1 Row addressing

`address(layer_slot, row_id, &addr)` gives `payload_off`, the aligned `window_off`, `window_len` and
`in_slot`. Nothing else in the pipeline needs to know that a row is 264 bytes at a 264-byte stride.

### 2.2 Sizing

`queue_depth >= 48 × M × in-flight_batches`, because a batch's rows must stay resident until
`release()` — slots cannot be recycled mid-batch. `M=1` → 48, `M=6` → 288, `M=6` double-buffered →
576. Above 65,535 slots the registered-buffer index space runs out, which is `M≈1365`.

---

## 3. Measured latency

Platform: 24-core x86-64, kernel 7.0.0-44. Volumes: `/srv/dev-bulk` = **Samsung 860 EVO SATA SSD**
on ext4; `$MNT/ai-active` = **INTENSO NVMe** (`nvme2n1`) on ntfs3; `$MNT/e` = **Toshiba HDWD110
spinning disk**. Method: `bench_engram_iouring` builds a 256 MiB file of offset-derived patterns in
`$WORK` (deleted at exit), then drives the real `EngramStreamer` submit path with a
distribution-faithful id stream — every position needs 2 layers × 24 columns of uniformly random
rows, exactly like the real hash table. Payload bytes are checked against the file pattern on every
batch, so a fast-but-wrong path cannot pass.

### 3.1 Batch latency (ext4 / 860 EVO, two independent runs)

| config | rows | p50 | p90 | p99 | submit p50 | rows/s | amplification |
|---|---|---|---|---|---|---|---|
| `M=1` @512 | 48 | **638 / 665 µs** | 727 / 812 | 917 / 873 | 195 / 183 | 74 k | 2.90× |
| `M=6` @512 | 288 | **3077 / 2860 µs** | 4030 / 3354 | 16.1 ms / 3.49 ms | 3150 / 2579 | 79–99 k | 2.91× |
| `M=1` @4096 | 48 | 933 µs | 1073 | 1844 | 5 | 50 k | 16.46× |
| `M=6` @4096 | 288 | 4783 µs | 5021 | 5294 | 43 | 61 k | 16.49× |

Queue-depth sweep @512 (one batch = `n_pos × 48` rows): 48 → 745 µs · 96 → 1268 · 144 → 1804 ·
288 → 3707 · 576 → 6570 · 1152 → 13,584. Throughput is flat at 74–101 k rows/s from `n_pos=3`
onwards, i.e. the device saturates immediately and extra depth buys nothing.

The 4 KB-alignment run exists to price the amplification: 16.46–16.50× against a predicted 16.51×,
and 2.90–2.91× against a predicted 2.94× for 512-B alignment. **`align = 512` moves 5.6× fewer bytes
at the same latency**, because the device reads a full page internally either way — so use 512.

### 3.2 Do the reads fit the windows?

Required sustained random-read IOPS, from the row counts in `ENGRAM_SPEC.md` §5.1:

| deadline | rows | IOPS needed | measured ceiling | verdict |
|---|---|---|---|---|
| all 48 in layer 0 (~150 µs) | 48 | 320,000 | 72,000–101,000 (SATA) / 50,000–94,000 (NVMe) | **missed by 3.2–4.4×** |
| `M=1` in 0.15 + 1.2 ms | 48 | 35,600 | same | **met**, p99 = 873–917 µs |
| `M=6` in 0.15 + 1.2 ms | 288 | 213,000 | same | **missed by 2.3×** (`M=6` p50 ≈ 3.0 ms) |

Single-read reference points on the same volumes: 860 EVO 4 KB O_DIRECT ≈ 1.1–2.0 ms *serial* (the
measured QD1 mean is dominated by host contention; the minimum is 145 µs), INTENSO NVMe 4 KB
O_DIRECT = **110 µs mean / 55 µs min** (n=150, random over 1.6 GB), HDD 4 KB random = **4055 µs mean,
247 IOPS**. The HDD figure is the number that matters most today: the engram tables currently live
on `$MNT/e`, where one token's 48 serial random reads would cost ≈ 195 ms.

### 3.3 Does the overlap actually happen?

`bench_engram_iouring` sleeps a fake compute window between submission and drain. Residual wait
after the window, on the NVMe (255-deep queue):

| config | total p50 | submit p50 | residual drain p50 | hidden by the window |
|---|---|---|---|---|
| `M=6`, no window | 3458 µs | 882 | — | — |
| `M=6`, +1.2 ms window | 3307 µs | 882 | **1250 µs** | ~1.2 ms of 3.46 ms |
| `M=1`, +0.15 ms window | 866 µs | 117 | **493 µs** | ~0.15 ms of 0.87 ms |

So yes: the submitted I/O runs during the caller's compute, and the wait shrinks by exactly the
window length. On the SATA SSD the same table shows the window hiding ~nothing — not because the
code fails to overlap, but because `io_uring_enter(to_submit=288)` itself blocks for 2.6–3.1 ms on a
queue that is only 32 deep (block-layer tag back-pressure). Depth decides whether prefetch is
non-blocking: 32-deep SATA ⇒ 2.6–3.1 ms of submission; 255-deep NVMe ⇒ 0.88 ms.

**This was a real bug first, caught by this measurement**: the initial `submit()` only wrote SQEs and
never called `io_uring_enter`, so nothing reached the device until `wait()` — a 1.2 ms window
absorbed 5% of a batch instead of ~40%. With the `enter(min_complete=0)` added, the same window
absorbs 1.2 ms.

---

## 4. What the platform audit turned up

1. **`IORING_OP_READ_FIXED` is broken on this kernel.** Kernel 7.0.0-44 returns `-EFAULT` for
   registered-buffer reads on every alignment tried — including a 30-line standalone repro with a
   page-aligned, pre-faulted, 4 KB registered buffer on ext4 (§ transcript). Plain
   `IORING_OP_READ` with an O_DIRECT fd into the same pool works and delivers byte-correct data.
   The adaptive `open()` therefore reports `io_uring(O_DIRECT,READ)|...|registered=0`. This is why
   the pool is addressed through `sqe->addr` rather than `buf_index`; nothing else changes.
2. **`ntfs3` (the production mount) rejects the fixed-buffer path but honours O_DIRECT.** Synchronous
   `pread(O_DIRECT)` on `$MNT/ai-active` gives 110 µs — genuine device reads. `READ_FIXED` fails with
   `EFAULT` there too, so the same fallback applies (`registered=0`). Consequence: put the engram
   tables on an ext4/XFS partition of the NVMe; ntfs3 buys nothing and costs you the registered-buffer
   path.
3. **The tables are on the wrong disk.** `$MNT/e` is a 2.5″ Toshiba HDD (247 IOPS random). A single
   token's 48 rows would cost ~195 ms of seek time there. `$MNT/ai-active` has 297 GB free, which
   holds the tables as fp8 (202.758 GB) with 94 GB to spare, or comfortably at 4 bits (104.451 GB).
4. **Numbers were validated before they were believed.** An earlier run reported 2.3 M rows/s on the
   NVMe; that was 48 instant `EFAULT` completions being counted as successes because `wait()` only
   counted completions. `wait()`/`ready()` now inspect `cqe->res` against the requested length, so a
   failed or short read fails the batch. Every number in §3 is from runs with `io_errors=0` and
   byte-for-byte payload verification.
5. **The host is noisy.** The 860 EVO's serial QD1 4 KB latency swings between 145 µs and 9 ms
   depending on what else is running (147k+ IOPS-box shared with other workers). Batch p50s were
   reproducible within ~10% across runs; p99s are not, and are quoted as measured rather than
   smoothed.

---

## 5. Optional 4-bit Engram compressor

`vj_engram_pack4.cpp` — streaming, bounded memory (peak RSS 29 MB), no format dependencies.
`--in` is opened read-only; `--out` is refused unless it resolves inside the current directory.

| encoding | B/row | mean cos | min cos | mean relL2 | p99 relL2 | max err / block scale |
|---|---|---|---|---|---|---|
| fp8 baseline (today) | 264 | 1.0 | 1.0 | 0 | 0 | 0 |
| **int4 group-32** | **136** | 0.992718 | 0.985951 | 0.120 | 0.142 | 2.000 |
| int4 group-64 | 132 | 0.991186 | 0.981619 | 0.132 | 0.157 | 2.000 |

* Footprint: 768,022,850 rows × 136 B = **104.451 GB** from 202.758 GB (1.94×), against the brief's
  "~102 GB" — that estimate omitted the 8 scale bytes per row.
* Throughput: 191–213 MB/s in, 724–826 k rows/s ⇒ the full 202.76 GB repacks in ≈16 min
  single-threaded.
* Round-trip: `--verify` re-encodes from the packed file and matches bit-for-bit (0/200,000 rows
  differ), so the on-disk format is self-describing.

**The brief's quality target was wrong, and that is the important finding.** relL2 ≈ 0.02–0.05 is a
5–6-bit result; at 4 bits the quantiser's own floor is `absmax/7/√12` relative error ≈ 0.098, and the
e8m0 nearest-power-of-two scale pushes it to 0.12. Measured, with an exact (non-e8m0) scale:
4 bits 0.0979, 5 bits 0.0462, 6 bits 0.0226, 7 bits 0.0112 — clean halving per bit, so the codec is
correct and the expectation was not. If a relL2 ≤ 0.05 budget is real, the format must be 5-bit
(168 B/row, 1.57× packing); the tool keeps one e8m0 scale per group, so that is a one-constant change.

**But 4-bit barely helps the read path** (`ENGRAM_SPEC.md` §5): at 512-B alignment the per-token
window drops 37.2 → 31.1 kB (17%), at 4 KB alignment 209 → 203 kB (**3%**) — because 4 KB is a full
page whatever the row size. Its value is footprint and cache residency, not token latency. The
latency lever is IOPS, and the row *count* (48/token) is fixed by the format.

---

## 6. Limits of what was measured

* **The real Engram shards were never readable here.** `model-00047/00048` are absent and the shards
  that are present are truncated downloads, so every latency number is a *synthetic but
  distribution-faithful* replay (uniform random rows at a 264-byte stride), and the shard byte
  offsets in `ENGRAM_SPEC.md` §2.2 are computed from a rule confirmed on local shards rather than
  read from the real header. `tools/probe_shard.py --shard …` settles them in one command.
* **The GPU windows are taken as given** (150 µs / 1.2 ms) — measuring them would need the MI50s,
  which are out of scope for this worker. The benchmark therefore *injects* the window with
  `nanosleep` and reports the residual wait, which is the part that matters.
* **No device-cache flushing.** O_DIRECT bypasses the page cache, but the drives' own caches were not
  purged (needs root), so these are optimistic-but-real device numbers for a 256 MiB working set.
* Numbers come from a shared host; re-run `bench_engram_iouring --bench` on an idle machine, or with
  `--file /path/on/the/target/volume`, before quoting them anywhere.

---

## 7. Reproducing everything

```sh
make all                       # zero warnings, C++17, no liburing needed
make verify                    # rebuilds .bin, re-runs engram.py reference, checks all 6048 ids
make bench                     # 256 MiB temp file in this directory, deleted afterwards
nice -n 10 ./build/vj_engram_pack4 --selftest 20000
nice -n 10 .venv/bin/python tools/probe_shard.py --verify-local --predict
nice -n 10 ./build/bench_engram_iouring --bench --file /path/to/big/file --size-mb 256   # read-only
```

`make verify` prints `0 mismatched ids out of 129280`, `48 primes over 2 layers, 0 mismatches`,
`6048 ids checked, 0 mismatches`, `PASS`.

`.venv/` (1.1 GB: `torch==2.15.0+cpu`, `tokenizers==0.23.3`, `numpy`, `sympy`) exists only so the
parity proof can regenerate its ground truth by *running the real `engram.py`*. Nothing that ships
needs it: `engram_hash_tables.bin` is already built, and the C++ side has no Python dependency. Delete
it freely; `build_hash_tables.py --impl stdlib` rebuilds the `.bin` with no third-party package at all.
