# REPORT.md — `w19`: two-region (split-tensor) Engram reads for `DeepSeek-V4.1-Flash-1214`

Fixes `w14` Finding #6. `w5`/`w9`'s `EngramStreamer` assumed the Engram tables are stored as 264-byte
interleaved rows (`256 B FP8 + 8 B E8M0`). The real checkpoint does not store them that way: the fp8
payload and its E8M0 scales are **two separate tensors per layer**. Pointing `data_offset` at
`embed.weight` with `stride = 264` reads the wrong bytes for every row, and the only way w5/w9's
assumption could ever have been true is a **202.8 GB repack** of the checkpoint.

This worker implements a **two-region `io_uring O_DIRECT` mode**: each `TableSource` takes the
`weight` offset (256 B/row) and the `scale` offset (8 B/row) of the real shard, both are read
in place, and the 264-byte `(weight[256] || scale[8])` entry is assembled in the host-RAM LRU, so
downstream consumers keep the identical `row()` interface. **No repack, no copy, zero extra disk.**

Everything here ran on CPU: C++17 + Python + `syscall(__NR_io_uring_*)`. No `/dev/kfd`, no `gpuq`,
no `rocm-smi`, no GPU code path, no edit of any live tree — all work is inside
`/srv/dev-bulk/builds/vj-ds41-1214/w19-engram-two-region`. Date 2026-12-14. Every number below is
pasted from `build/*.log`.

## 0. Bottom line

| deliverable | status | the honest caveat |
|---|---|---|
| Real offsets/shapes/dtypes | read out of `real_schema.json`: `layers.{1,14}.engram.embed.weight` F8_E4M3 `[384006168, 256]` / `[384016682, 256]`, `...embed.scale` F8_E8M0 `[N, 8]`, layer 1 in shard 47 (`header_len 656`), layer 14 in shard 48 (`header_len 664`) | the **shards themselves are not on this box** (`source: http-range` in the schema). Validation is against the declared offsets *and* a synthetic file with the identical layout, not against the 202.8 GB of real bytes. |
| Two-region `io_uring O_DIRECT` mode | `TableSource::two_region_from_safetensors()` + `split_address()` + `prefetch_rows()` issuing the payload read and the scale read in one batch; scale windows coalesced per sector (1.74 rows/read measured, 64 rows/sector theoretical) | the coalescing win depends on row adjacency; random n-gram ids give 1.74 rows per scale read, not 64 |
| Bit-exact assembly | **330,652 gathered lookups byte-compared, 0 mismatches**, plus 8,165 Python-generated golden records, at M=1, M=6, M=512, on both io_uring and the preadv fallback | the reference is a buffered `pread` of the same file at the same offsets, plus a header-only Python extraction. Both agree; neither is the real model's emb table. |
| Latency delta (two-region vs interleaved) | **M=1 +56.7%, M=6 +77.8%, M=512 +26.5%** (no LRU); with a cold 1 GB LRU **+58.8% / +63.7% / +61.1%**; with a warm LRU **±0.0%** (everything is a RAM hit) | measured on a **SATA SSD** (`/srv/dev-bulk` = `sda1`), a shared box, and a 256 MB synthetic file, not the model NVMe |
| "zero 203 GB repack" | 202.8 GB of table bytes are read in place; the repack that w5/w9 needed is 0 B | the repack it avoided was measured, not assumed: **≈13–27 min** of pure sequential I/O on this filesystem (two probes: 176/446 and 408/483 MB/s read/write) |
| Latent w5/w9 bug found on the way | forcing `Config::align` into a **buffered** fallback made every window larger than the 264 B slot: out-of-bounds slot reads. Now alignment is O_DIRECT-only; the preadv path verifies bit-exact (0/49,152 mismatches) | this bug is *reachable* in w5/w9 but probably never triggered, because production left `Config::align = 0` |

## 1. The real layout, and why a 264-byte stride is wrong

`./build/bench_two_region --schema` (log: `build/schema.log`), read out of
`/srv/dev-bulk/builds/vj-ds41-1214/real_schema.json`:

| model layer | tensor | dtype | shape | shard | header_len | data_offsets | byte range in shard | bytes |
|---|---|---|---|---|---|---|---|---|
| 1 | `layers.1.engram.embed.weight` | F8_E4M3 | 384006168 x 256 | `model-00047-of-00048.safetensors` | 656 | [0, 98305579008] | 664..98305579672 | 98305579008 (91.6 GiB) |
| 1 | `layers.1.engram.embed.scale` | F8_E8M0 | 384006168 x 8 | `model-00047-of-00048.safetensors` | 656 | [98305579008, 101377628352] | 98305579672..101377629016 | 3072049344 (2.9 GiB) |
| 14 | `layers.14.engram.embed.weight` | F8_E4M3 | 384016682 x 256 | `model-00048-of-00048.safetensors` | 664 | [0, 98308270592] | 672..98308271264 | 98308270592 (91.6 GiB) |
| 14 | `layers.14.engram.embed.scale` | F8_E8M0 | 384016682 x 8 | `model-00048-of-00048.safetensors` | 664 | [98308270592, 101380404048] | 98308271264..101380404720 | 3072133456 (2.9 GiB) |

Both layers: **202,758,032,400 B = 188.83 GiB = 202.8 GB**. That is the number that would have to be
read *and written* to build the 264-byte interleaved file w5/w9 assumed.

What the old formula does to layer 1 (`data_offset = weight_off`, `stride = 264`):

| row | interleaved read `[r*264, r*264+264)` | real payload `[r*256, r*256+256)` | real scales `[W + r*8, +8)` | what the 264-stride read actually contains |
|---|---|---|---|---|
| 1 | 264..528 | 256..512 | 98305579016..98305579024 | fp8 bytes drifted 8*r, plus 8 payload bytes where the scales should be |
| 2 | 528..792 | 512..768 | 98305579024..98305579032 | fp8 bytes drifted 8*r, plus 8 payload bytes where the scales should be |
| 1000000 | 264000000..264000264 | 256000000..256000256 | 98313579008..98313579016 | fp8 bytes drifted 8*r, plus 8 payload bytes where the scales should be |
| 100000000 | 26400000000..26400000264 | 25600000000..25600000256 | 99105579008..99105579016 | fp8 bytes drifted 8*r, plus 8 payload bytes where the scales should be |
| 384006167 | 101377628088..101377628352 | 98305578752..98305579008 | 101377628344..101377628352 | past the end of the weight tensor: into the scale tensor / EOF |

Row 1 is already off by 8 bytes and every later row drifts 8 B further: the returned "scale" bytes are
fp8 payload, and the payload is a shifted copy of its neighbour. It fails silently — no error, no short
read, just wrong model input.

## 2. What was implemented

### 2.1 API (`vj_engram_iouring.hpp`)

```cpp
struct TableSource {
  std::string path; uint32_t layer_id; uint64_t data_offset, n_rows, row_bytes; bool packed4;
  // [w19] split-tensor layout, exactly what the checkpoint ships:
  bool     two_region      = false;
  uint64_t weight_offset   = 0;    // absolute file offset of weight row 0
  uint64_t scale_offset    = 0;    // absolute file offset of scale row 0
  uint32_t weight_row_bytes = 256; // F8_E4M3
  uint32_t scale_row_bytes  = 8;   // F8_E8M0
  static TableSource two_region_from_safetensors(path, layer_id, weight_data_off,
                                                 scale_data_off, n_rows, header_len);
};
```

`two_region_from_safetensors()` adds `8 + header_len` to the header's `data_offsets`, which is the
only conversion a safetensors consumer has to do. Existing aggregate initialisers
(`{path, layer, off, rows, 264, false}`) still compile: the new members sit after `packed4` with
defaults, so interleaved sources are untouched.

New/changed `EngramStreamer` surface:

* `SplitAddress` + `split_address(layer_slot, row_id, …)` — both windows of one row, exposed for tests
  and for the bench's offset cross-check against the Python golden data.
* `row_at_split(ticket, i, &weight, &wlen, &scale, &slen)` — both halves, zero copy.
* `assemble_row_at(ticket, i, dst, dst_bytes)` — the stitch (`memcpy 256`, `memcpy 8`; a single
  `memcpy 264` for interleaved). This is the *only* place the two layouts differ downstream.
* `row_assembled(ticket, pos, layer_slot, col, dst, …)` — `row()` with the full entry, for consumers
  that cannot take two pointers. `row()` itself keeps its w5 meaning (payload half in two-region mode).
* `copy_rows()` now always emits full entries (it goes through `assemble_row_at`).
* `StreamStats`: `weight_reads`, `scale_reads`, `scale_sector_hits`, `weight_window_hits`,
  `eof_short_reads`. `io_path()` reports `scale_align` and `two_region`.
* `Config::scale_align` (default 512) — the granule of the scale region, **independent of the payload
  granule**, because 8 B rows pack 64 to a 512 B sector and 512 to a 4096 B one.

### 2.2 Reads: two per row, both aligned, coalesced per sector

`prefetch_rows()` runs the w9 window-sharing pass **twice**: once over the payload windows, once over
the scale windows (ascending `(file, offset)`, one read per distinct aligned window, `pass_start`
guards so a scale pass can never accidentally share a payload read). Per key it stores
`(row_read, row_in_slot)` and `(row_scale_read, row_scale_in_slot)`, so both halves are located by
`slot * slot_bytes + in_slot`.

At `align = 512` a payload window holds 2 rows (16 at 4096) and a scale window holds up to 64 rows
(512 at 4096). Measured on random n-gram ids: **1.575 io reads per missed row** (1 payload + 0.575
scale, i.e. 1.74 rows share each scale read) versus 1.000 for interleaved.

`prefetch_ids()` (w5's original entry point) also expands to two reads per lookup in two-region mode,
keeping dedup semantics; its `row()`/`row_at_split()` stay consistent.

### 2.3 Assembly in the host-RAM LRU (`vj_engram_prefill_cache.*`)

`wait_and_gather_chunk()` no longer copies straight out of the pool slot; it assembles:

```cpp
uint8_t* dst_row = c.rows.data() + u * row_bytes_;
streamer_->assemble_row_at(c.ticket, j, dst_row, row_bytes_);  // weight[256] || scale[8]
if (lru_on_) lru_.put(c.ukeys[u], dst_row);
```

So the LRU slab, `EngramPrefillCache::row()` and `lookup_row()` all hand out exactly the same
contiguous 264-byte entry the interleaved layout used to hold on disk; the scatter into the pinned
buffer and the hash-id → row mapping are unchanged. `PrefillCacheStats`/`ChunkInfo` gained
`weight_reads`/`scale_reads`/`two_region_chunks` so the split is visible in production counters.

### 2.4 Open-time probes (no silent layout assumption)

1. `self_test()` reads row 0 of the **payload tensor** (not the interleaved stride) through the
   candidate path.
2. `scale_self_test()` picks `align_scale` by reading row 0's scale window through the live path and
   comparing those bytes with an independent **buffered `pread`** of the same location. A refused
   granule (EINVAL) or a byte mismatch falls back to the payload granule and re-verifies. This is what
   makes "64 scale rows per 512 B sector" a proven property of the device rather than an assumption.
3. `open()` refuses a split geometry that does not add up: `weight_row_bytes + scale_row_bytes` must
   equal the `.bin`'s `row_bytes` (256+8 = 264).

### 2.5 Two bugs fixed while proving it

* **Alignment in buffered mode** (inherited from w5/w9). `if (!a.direct && cfg.align) p_->align = cfg.align;`
  kept a forced granule in buffered fallbacks, where `slot_bytes` is only `row_bytes` (264 B) while an
  aligned window can be 1024 B — an out-of-slot read. Alignment is now O_DIRECT-only; buffered windows
  are payload-sized. Proven by the preadv row in §3 (0/49,152 mismatches, was 48,544 before the fix).
* **Window tails past EOF**. A window is padded to the alignment granule, and a table's last row is not
  align-sized, so the kernel returns a *short* count with the bytes that exist. That used to be
  counted as an I/O error (the whole batch failed). Now a short read is accepted iff the caller's
  payload is inside the returned bytes (`in_slot + payload_len <= res`), and counted separately
  (`eof_short_reads`; 28 hits per M=512 chunk in this synthetic file, whose tables end at EOF).

## 3. Bit-exact verification (`build/verify.log`)

Synthetic 256 MB split-tensor shard (`gen_synthetic.py`): a **standard safetensors file** with
`layers.{1,14}.engram.embed.weight` `[491520, 256]` F8_E4M3 and `...embed.scale` `[491520, 8]` F8_E8M0,
weight before scale per layer, header_len 432, data base 440, table bytes 255,590,400 (247.5 MiB) — the
same ordering and relative placement as shards 47/48, at 1/780 the size. Bytes are a function of the
absolute file offset (w9's `pat()`), so a wrong offset cannot match.

Path exercised end to end: `HashPlanner` ids → in-chunk dedup → 256 MB host-RAM `RowLru` →
`prefetch_rows` (async worker, LBA-sorted, 512 B windows, coalesced scale sectors) →
`assemble_row_at` → gathered row / LRU entry.

| check | lookups byte-checked | mismatches | LRU hit share | LRU entries re-checked | result |
|---|---|---|---|---|---|
| Python golden: header-only extraction, 8,165 sampled rows | 8165 | 0 | – | – | **PASS** |
| M=1 (LRU warmed over conversations 0–99) | 3072 | 0 | 100.0% | 192 | **PASS** |
| M=6 (same) | 18432 | 0 | 100.0% | 1152 | **PASS** |
| M=512 (cold LRU, 8 chunks) | 196608 | 0 | 23.6% | 12288 | **PASS** |
| `EngramStreamer` API only (no dedup, no LRU), io_uring O_DIRECT, M=1 | 96 | 0 | – | – | **PASS** |
| `EngramStreamer` API only, io_uring O_DIRECT, M=512 | 49152 | 0 | – | – | **PASS** |
| `EngramStreamer` API only, **preadv fallback** (no O_DIRECT), M=1 | 96 | 0 | – | – | **PASS** |
| `EngramStreamer` API only, **preadv fallback**, M=512 | 49152 | 0 | – | – | **PASS** |
| control: interleaved file, M=512, every 7th lookup | 14044 | 0 | – | – | **PASS** |

**330,652 gathered lookups + 8,165 golden records, 0 mismatches.** Method, per lookup:

1. fresh buffered `pread` of `weight_offset + (row % N)*256` and `scale_offset + (row % N)*8` →
   expected `(weight[256] || scale[8])`;
2. `memcmp` against the gathered row from the cache (or `row_assembled()` output);
3. every 16th lookup also served from the LRU by its **real** (unfolded) key and compared, so the entry
   the insert path wrote is validated, not just the gathered copy;
4. the Python golden records are independently extracted **from the file using nothing but the
   header** (`name → dtype/shape/data_offsets`, then `pread`), and the library's own
   `split_address()` offsets are compared against `8 + header_len + data_offsets + row*256`.

The M=1/M=6 arms run after an LRU warm-up prefill of conversations 0–99 (w9's decode setup), which is
why their hit share is 100% here: the whole calibration corpus (617,721 distinct rows ≈ 183 MB) fits in
the 256 MB/1 GB LRU, matching w9's "this corpus cannot separate those budgets". M=512 starts cold.

## 4. Latency: two-region vs interleaved (`build/bench_run{1,2,3}.log`)

Identical bytes, identical lookups, identical dedup and LRU: the only difference is one 264-byte read
per row versus two aligned reads per row. Rotating A/B inside one loop, 3 runs, **median of the
per-run medians** (the box is shared; per-run medians are printed so the spread is visible).
`align = 512`, `scale_align = 512`, registered buffers, 65,535-slot pool, 256 MB files, O_DIRECT.

| M | cache | layout | median ms per run | median ms | p90 ms | io reads/chunk | payload reads | scale reads | KiB/chunk | rows/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | off | two-region | 1.40 / 1.46 / 1.41 | **1.41** | 2 | 96 | 48 | 48 | 60 | 30,897 |
| 1 | off | interleaved | 0.90 / 0.94 / 0.88 | **0.90** | 1 | 48 | 48 | 0 | 36 | 48,539 |
| 1 | 1 GB, cold | two-region | 1.25 / 1.28 / 1.27 | **1.27** | 2 | 63 | 31 | 31 | 39 | 28,865 |
| 1 | 1 GB, cold | interleaved | 0.82 / 0.80 / 0.80 | **0.80** | 1 | 31 | 31 | 0 | 24 | 45,468 |
| 1 | 1 GB, warmed | two-region | 0.01 / 0.01 / 0.01 | **0.01** | 0 | 0 | 0 | 0 | 0 | – |
| 1 | 1 GB, warmed | interleaved | 0.01 / 0.01 / 0.01 | **0.01** | 0 | 0 | 0 | 0 | 0 | – |
| 6 | off | two-region | 6.65 / 6.86 / 6.39 | **6.65** | 9 | 572 | 287 | 284 | 358 | 41,069 |
| 6 | off | interleaved | 3.74 / 3.92 / 3.69 | **3.74** | 5 | 287 | 287 | 0 | 215 | 70,511 |
| 6 | 1 GB, cold | two-region | 3.83 / 3.79 / 3.86 | **3.83** | 7 | 272 | 136 | 135 | 170 | 37,770 |
| 6 | 1 GB, cold | interleaved | 2.37 / 2.34 / 2.33 | **2.34** | 4 | 136 | 136 | 0 | 102 | 63,103 |
| 6 | 1 GB, warmed | two-region | 0.07 / 0.05 / 0.07 | **0.07** | 0 | 0 | 0 | 0 | 0 | – |
| 6 | 1 GB, warmed | interleaved | 0.07 / 0.05 / 0.07 | **0.07** | 0 | 0 | 0 | 0 | 0 | – |
| 512 | off | two-region | 266.24 / 268.15 / 271.74 | **268.15** | 327 | 30,239 | 19,200 | 11,038 | 19,983 | 71,459 |
| 512 | off | interleaved | 209.06 / 211.91 / 212.61 | **211.91** | 248 | 19,203 | 19,203 | 0 | 14,448 | 91,179 |
| 512 | 1 GB, cold | two-region | 114.92 / 119.64 / 118.91 | **118.91** | 253 | 11,311 | 6,658 | 4,653 | 7,330 | 56,824 |
| 512 | 1 GB, cold | interleaved | 73.79 / 76.23 / 72.52 | **73.79** | 200 | 6,659 | 6,659 | 0 | 5,005 | 77,131 |

### Delta (two-region minus interleaved, median of medians)

| M | cache | interleaved ms | two-region ms | delta ms | delta % | extra io reads/chunk | extra KiB/chunk |
|---|---|---|---|---|---|---|---|
| **1** | none | 0.90 | 1.41 | **+0.51** | **+56.7%** | +48 | +24 |
| **1** | 1 GB, cold | 0.80 | 1.27 | +0.47 | +58.8% | +32 | +15 |
| **1** | 1 GB, warmed | 0.01 | 0.01 | +0.00 | +0.0% | +0 | +0 |
| **6** | none | 3.74 | 6.65 | **+2.91** | **+77.8%** | +285 | +143 |
| **6** | 1 GB, cold | 2.34 | 3.83 | +1.49 | +63.7% | +136 | +68 |
| **6** | 1 GB, warmed | 0.07 | 0.07 | +0.00 | +0.0% | +0 | +0 |
| **512** | none | 211.91 | 268.15 | **+56.24** | **+26.5%** | +11,036 | +5,535 |
| **512** | 1 GB, cold | 73.79 | 118.91 | +45.12 | +61.1% | +4,652 | +2,325 |

Reading it:

* The cost is exactly what the layout implies: **two reads instead of one per missed row**
  (1.575 vs 1.000 measured). At M=1/M=6 the chunks are too small to amortise anything, so the delta is
  the raw device cost of the second read: +57% (48 extra reads of ~512 B) and +78% (285 extra).
* At M=512 the delta drops to **+26.5%** without an LRU, because window sharing and scale-sector
  coalescing recover part of it: 30,239 reads for 19,200 rows, i.e. 11,038 scale reads for 19,200
  scale rows (**1.74 rows per scale read**). The cold-LRU column looks worse (+61%) only because it
  divides the same extra per-miss cost by a smaller number of misses.
* With an LRU the absolute cost is dominated by the misses, so the *relative* delta rises with a
  higher hit rate — the delta is per *missed* row, not per lookup.
* When the LRU has everything (warmed decode), the layout difference is **0.00 ms**: 0.01 ms per step
  either way. Two-region's penalty is a cold-miss penalty, and the host-RAM cache is what removes it.
* Read amplification per payload byte is 4.04x (two-region) vs 2.92x (interleaved) at 512 B granules:
  1,066 B requested for 264 B of payload. Both are dominated by O_DIRECT's 512 B minimum, not by the
  split itself.

### 4.1 The scale granule matters (M=512, no LRU, 30 chunks)

| requested `scale_align` | resolved | slot_bytes | mean ms | io reads/chunk | payload | scale | scale rows per scale read | bytes/chunk KiB |
|---|---|---|---|---|---|---|---|---|
| 512 | 512 | 1024 | 270.42 | 29,637 | 18,727 | 10,910 | 1.75 | 19,569 |
| 4096 | 4096 | 8192 | **227.70** | 20,648 | 18,727 | **1,921** | **9.94** | 21,799 |

Coalescing 64 (or 512) scale rows per read is real, and the granule is a tunable: 4096 B gives 5.7x
fewer scale reads and 16% lower latency here, at the cost of 11% more bytes read and an 8x larger pool
slot (8,192 B × 65,535 slots = 512 MB of arena, versus 64 MB at 512). Default stays 512 (less
amplification, 8x smaller pool); the A/B is one config field.

### 4.2 The repack this avoids (`build/repack.log`)

Measured on this filesystem with a 512 MB temp file that is deleted again: sequential write 387 MB/s,
sequential read 466 MB/s (other probe runs on this shared box: 176/446 and 408/483 MB/s). A 264-byte
interleaved copy of the 202.8 GB table set means reading 202.8 GB and writing 202.8 GB:
**≈958 s (16.0 min)** of pure I/O before the first Engram row can be read (13–27 min across the three
probes), plus 202.8 GB of extra disk. Two-region mode does neither.

## 5. What this does not prove

* **The real shards are not on this box.** `real_schema.json` says `source: http-range`; only headers
  were fetched. The offsets, dtypes and shapes are the real ones, and the synthetic file reproduces the
  layout exactly — but no byte of the actual 202.8 GB was read.
* **The device is a SATA SSD, not the model NVMe.** Absolute latencies are ~100x what an NVMe at
  queue-depth 32+ would give; the *ratio* between the two layouts is what transfers, and even that
  ratio is device-specific (a device with high per-read overhead makes the second read hurt more).
* **The box is shared.** Identical configs drift by up to ~30% between runs (w9 saw the same). The
  tables use median-of-medians over 3 runs with rotating A/B; treat ±10% on the deltas as noise.
* **The 256 MB file flatters both layouts.** A real table is 800x larger than the page cache; here the
  whole file nearly fits in RAM, which is why every read is issued with O_DIRECT (the page cache is
  never consulted). Random access within 256 MB still has better locality than within 101 GB.
* **No GPU, no H2D.** "Zero exposed stall behind a 250 ms compute window" is a property of the w9
  scheduler and was not re-measured here; this worker only changes what the reads cost.
* **Pool capacity changed meaning.** Two reads per row means a batch of U rows needs 2U slots: with
  `queue_depth = 65535` the largest single batch drops from ~65k rows to ~32k. M=1024 needs ~51.5k
  reads and still fits, but a caller that raises M further must raise `queue_depth` (message added).

## 6. Files and reproduction

```
vj_engram_iouring.hpp/.cpp          w5+w9 + two-region mode (diff vs w9: w9_to_w19_*.diff)
vj_engram_prefill_cache.hpp/.cpp    assembly at LRU insert + split-tensor counters
bench_two_region.cpp                --schema --verify --bench --repack-cost
gen_synthetic.py                    split-tensor safetensors + interleaved control + golden sample
agg_bench.py                        folds N bench runs into one median-of-medians table
Makefile                            all / files / schema / verify / bench / clean-files
engram_hash_tables.bin              copied from w9 (layer ids 1 and 14, 24 hash cols, row_bytes 264)
syn/                                generated by gen_synthetic.py, deleted after the runs
```

The synthetic files (509 MB) were removed after the measurements, per the brief. What remains is the
evidence: `build/{schema,verify,bench_run1..3,repack}.log`, `build/split_meta.json` (header_len 432,
data base 440, the four tensors' data_offsets) and these hashes, recorded before deletion:

```
db072397f5f4b2a13c77d54a803101434044dfe7c3faff29f7532c7124eea095  syn/split.safetensors
593eaca015fde1e1eb146273e20b854cfc3bbe3156012a89445e68f3ed41a7ef  syn/interleaved.bin
5b69bb7e05734d1999e4bd55a5a17539aac0270540a0a822fd4637870c72b55f  syn/golden.bin
```

Reproducibility was checked rather than assumed: `make files` regenerates all three files and
`--verify` reproduces the table in §3 exactly (`build/verify_repro.log`, same 3,072 / 18,432 /
196,608 lookups, 0 mismatches, `VERIFY: PASS`). The content is a pure function of the file offset and
the golden sample is seeded with 1214, so the bytes are stable.

```bash
make                                   # builds build/bench_two_region
make files                             # python3 gen_synthetic.py --dir syn  (~15 s, 509 MB)
./build/bench_two_region --schema      # real offsets + the stride-bug table
./build/bench_two_region --verify      # bit-exactness  -> VERIFY: PASS
./build/bench_two_region --bench       # latency tables (3 runs, then agg_bench.py)
./build/bench_two_region --repack-cost # what the repack would have cost
python3 agg_bench.py build/bench_run1.log build/bench_run2.log build/bench_run3.log
```

Integration in production is one call per layer, with the offsets the shard header already gives:

```cpp
std::vector<vj::TableSource> src = {
  vj::TableSource::two_region_from_safetensors(
      "model-00047-of-00048.safetensors", 1, /*weight data_off*/ 0, /*scale*/ 98305579008ull,
      384006168, /*header_len*/ 656),
  vj::TableSource::two_region_from_safetensors(
      "model-00048-of-00048.safetensors", 14, 0, 98308270592ull, 384016682, 664) };
vj::EngramStreamer::Config cfg;      // queue_depth must now cover 2 reads per row
cfg.queue_depth = 65535;             // align/scale_align left at their probed defaults
```
