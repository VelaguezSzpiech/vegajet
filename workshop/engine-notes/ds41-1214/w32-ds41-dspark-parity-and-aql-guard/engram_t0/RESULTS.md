# t=0 async Engram prefetch — design, patch, measurement

DeepSeek-V4.1-Flash injects n-gram table rows at **layer 1** and **layer 14**
(`config.json: "engram_layer_ids": [1, 14]`). At t=0 (first token of a turn, or first token after a
long think pause) the synchronous fetch of those two layers' hash windows is on the critical path of
the first decode step. This work adds a t=0 prefetch that issues **both** layers in **one** io_uring
submission before layer 0 launches and lets each layer be joined separately.

Everything here was produced on this machine, CPU only. No GPU was opened, no `/dev/kfd`, no `gpuq`,
no `rocm-smi`, no HIP. Nothing outside the work directory was written; the w19 and w9 trees and
`$MNT/ai-active` were only read (and the one read on `$MNT/ai-active` is an existing file).

Work directory: `/srv/dev-bulk/builds/vj-ds41-1214/w32-ds41-dspark-parity-and-aql-guard/engram_t0/`

```
t0_engram_prefetch.patch     the deliverable patch (2237 lines, -p1)
BENCHOUTPUT.txt              verbatim stdout of the canonical run (200 iterations/arm)
BENCHOUTPUT_NTFS3.txt        verbatim stdout of the read-only arm on $MNT/ai-active (ntfs3)
RESULTS.md                   this file
logs/VERIFY.log              patch dry-run / apply / build / grep evidence
logs/bench.stderr.txt        stderr of the canonical run (the loud fallback warning lives here)
logs/run_cmd.txt             the exact commands
a/                           pristine copy of the w19 sources the patch applies to
b/                           same tree + the new files (what the patch encodes)
apply/                       a/ + the patch applied + built binaries
b/syn/                       the synthetic split-tensor table measured against
```

---

## 1. Files added, sizes

| file | lines | role |
|---|---|---|
| `vj_engram_t0_prefetch.hpp` | 222 | API, `T0Config`, stats, state machine documented |
| `vj_engram_t0_prefetch.cpp` | 1107 | the prefetcher: LRU probe, hashing, one batched submit, per-layer join, pread fallback |
| `bench_t0_prefetch.cpp` | 854 | the benchmark |
| `Makefile` | +19 / −5 lines | `$(B)/vj_engram_t0_prefetch.o`, `$(B)/bench_t0_prefetch`, `t0`, `t0-bench`; `all` and `clean` updated |

`patch -p1` from the w19 tree root adds the three new files and edits `Makefile` only. Nothing else
in w19 is touched: the reader, the cache and the addressing code are used **as-is**.

## 2. The API, exactly as implemented

```cpp
namespace vj {
struct T0Config {
  size_t max_positions   = 8;        // token_ids per submit (a turn's first token = 1)
  size_t ring_entries    = 2048;     // one batch must be one submission; a bigger batch is refused
  size_t lru_bytes       = 64 << 20; // host-RAM row cache; 0 disables
  bool   use_lru         = true;
  std::vector<uint64_t> io_fold_rows;   // synthetic-table support only (0 = identity)
  bool   force_pread     = false;    // exercise the fallback
  bool   submit_on_thread= true;     // run the single io_uring_enter() on a helper thread
  bool   submit_offload  = false;    // alternative: mark SQEs IOSQE_ASYNC (io-wq)
  double submit_block_warn_us = 200.0;
  bool   verbose = false, allow_cross_thread = false;
};

class T0Prefetcher {
 public:
  bool open(const std::vector<TableSource>& sources, const HashTables& tables,
            const T0Config& cfg, std::string* err);
  void close();

  void submit_t0_prefetch(const std::vector<int32_t>& token_ids);  // before layer 0, never blocks
  void await_layer_engram(int layer_id);                           // join one layer (1 or 14)

  // additive inspection
  bool   layer_rows(int layer_id, const uint8_t** rows, size_t* n_pos, size_t* n_cols) const;
  bool   layer_complete_now(int layer_id) const;   // non-blocking, syscall-free CQ peek
  void   set_sequence_position(size_t pos);
  void   reset_sequence();
  void   reset_step();
  T0State state() const;                           // Idle | InFlight | Ready
  const T0Stats& stats() const;
  void   reset_stats();
  const std::string& last_error() const;
  const char* backend_name() const;                // "io_uring(O_DIRECT,READ)" | "pread(worker)"
  const std::string& io_path() const;
  size_t align() const, slot_bytes() const, ring_entries() const, lru_size() const;
  bool   using_lru() const;
  double now_us() const;
};
}
```

`layer_rows(layer_id, ...)` hands back `[n_pos][24]` contiguous 264-byte rows owned by the
prefetcher (valid from the matching `await_layer_engram` until the next submit that starts a step).

## 3. Design

### 3.1 State machine

```
     Idle --submit_t0_prefetch()--> InFlight --all windows reaped--> Ready
       ^                               |                              |
       |                               | second submit in the same    | await_layer_engram(last)
       |                               | step is IGNORED (dup++)     |
       +-------------------------------+------------------------------+
                        (Ready + a new submit = next step, auto-reset)
```

* **Idle** – no step in progress.
* **InFlight** – the batch is queued; `submit_t0_prefetch()` again returns immediately and issues
  nothing. `stats().dup_submits_ignored` counts it. Verified, not asserted:
  `BENCHOUTPUT.txt` → `idempotent step: windows 96 -> 96, steps 1 -> 1, dup ignored 1, reads for the
  whole step 96 -> PASS (no double issue)`, on both transports.
* **Ready** – all windows of both layers are reaped and assembled; awaits are pure state checks. A
  submit arriving here starts a new step (nothing is in flight, so nothing can be double-issued).
* `await_layer_engram(l)` is legal in every state. In Idle it is a documented no-op
  (`await_without_submit++`). Awaiting a layer that already landed costs a state check plus the copy
  of that layer's 24 rows — **0.09 µs p50 measured** (§4d).

### 3.2 Why one submission for both layers

Both layers' windows (48 payload + 48 scale = 96 SQEs for one position) are written into the SQ ring
and published with a single `io_uring_enter(to_submit = n_windows, min_complete = 0)`. Two
independent read sets, one queue operation: the device sees layer 1 and layer 14 together on its
first visit instead of paying two queue-warmup round trips, and there is exactly one syscall per
step. `stats().submit_calls / steps == 1.000` in every arm of the run (a split batch is *refused*,
never truncated: if the window count exceeds the ring capacity the submit is rejected with a loud
error).

Per-layer completion is tracked through `sqe->user_data` = index into the window array; each
completion decrements that layer's pending counter only. So a single in-flight batch is joinable
layer by layer, which is the whole point: `await_layer_engram(1)` returns while layer 14 is still on
the device. Demonstrated in the self-check:

```
after await(1) returned: layer1 landed at 968.4 us, layer14 still in flight = YES;
                                          after await(14): layer14 landed at 1316.5 us
```

### 3.3 Why plain `IORING_OP_READ` + `O_DIRECT`

The deployment volume is ntfs3 (`/dev/nvme2n1p2 on $MNT/ai-active type ntfs3`), which accepts
`open(O_DIRECT)`/`pread(O_DIRECT)` but fails the registered-buffer read opcode with `EFAULT`. So the
new translation unit:

* opens each table file `O_RDONLY | O_DIRECT` and never with a synchronous flag;
* allocates its **own** 4096-aligned arena (8192 B per slot) and issues **plain `IORING_OP_READ`**
  into it — one SQE per covering window;
* never registers buffers, never uses the fixed-buffer opcode. Verified mechanically against the
  patch itself:

```
grep IORING_OP_READ_FIXED      0
grep IORING_REGISTER_BUFFERS   0
grep O_SYNC                    0        (see logs/VERIFY.log §6)
```

The only opcode emitted is `sqe->opcode = IORING_OP_READ;` (line 930 of the .cpp), and the only opens
are `O_RDONLY | O_DIRECT` with a buffered `O_RDONLY` retry if the filesystem refuses O_DIRECT.

For addresses the patch reuses `EngramStreamer::split_address()` / `address()` from w19 — the same
math already validated bit-exactly against the safetensors header — and opens that streamer with
`registered_buffers = false`, which pins w19's own probe chain to `io_uring+O_DIRECT` (plain READ).
**Note for the record:** w19's *default* is `registered_buffers = true`, i.e. plain w19 would try the
fixed-buffer opcode first on this volume and fall back after EFAULT. The new code never even attempts
it.

### 3.4 Host-RAM LRU first

Every `(layer_slot, row)` is probed in `vj::RowLru` — the exact class `EngramPrefillCache` uses, same
key layout `(layer_slot << 32) | row_id`. A resident row is copied out of RAM in
`submit_t0_prefetch()` and issues **no SQE at all**; misses are inserted into the LRU when their layer
is assembled. A step whose 48 rows are all resident issues zero SQEs, zero reads, and its await is a
state check. Measured: §4d — `steps with zero SQEs: 200 of 200`, `48.0 of 48` rows served from RAM.

### 3.5 `submit_on_thread` — the finding that changed the design

The contract is "never blocks in `submit_t0_prefetch`". Measured on this box, **that is not free**:
with a plain READ SQE the kernel issues the O_DIRECT read *inline in the thread that calls
`io_uring_enter`*, so a 96-window batch blocks the caller for the entire device service time. From
the standalone probe (`/tmp/ento`, reproduced by the `enter() on the caller` arm):

| path | `io_uring_enter` for 96 × 4 KiB O_DIRECT reads |
|---|---|
| ext4 on `/srv/dev-bulk` (SATA SSD) | 0.4–5.0 ms (blocking, issued inline) |
| ntfs3 on `$MNT/ai-active` (NVMe) | 30–400 µs (returns, completions land later) |

w19's M=1 numbers (1.55 ms mean per 96-read batch) are consistent with this: on ext4 nothing was ever
hidden, because the submit itself *is* the stall. So the patch puts the single `enter()` on an
internal helper thread with a spin-then-futex hand-off. The caller pays hashing + window build +
sort + hand-off only (50 µs p50 CPU), and the syscall runs while layer 0 computes. `T0Config`
exposes the three transports and the benchmark measures all of them:

* `submit_on_thread = true` (default): enter on the helper thread.
* `submit_on_thread = false`: enter on the caller — measured, it puts 657 µs p50 of CPU back on the
  caller (13.1× the default).
* `submit_offload = true`: mark SQEs `IOSQE_ASYNC` so the kernel offloads to io-wq instead. Keeps
  the submit short without a thread, but the io-wq workers issue blocking reads and the batch tail
  gets much worse (§4b).

### 3.6 Failure path

If `io_uring_setup()` fails (ENOSYS, seccomp, `io_uring_disabled`) or O_DIRECT is refused, the same
window list is served by one pread worker thread, so `submit_t0_prefetch` keeps its non-blocking
contract. The fallback announces itself **once, loudly, on stderr**:

```
[engram-t0] WARNING: io_uring/O_DIRECT unavailable (...).
[engram-t0] WARNING: falling back to the pread worker path. ...
```

`backend_name()` reports `pread(worker)`. Its own correctness and idempotency are checked by the same
self-check and it is measured in §4e — it is **much** slower (15.8 ms), which is the cost of losing
device-side queueing.

## 4. Measured results

**Environment.** kernel `7.0.0-44-generic`, 24 CPUs, `io_uring_disabled=0`.
Table file: `/srv/dev-bulk/.../engram_t0/b/syn/split.safetensors` — 2,112,000,448 B, 4,000,000 rows
per layer, on `/dev/sda1 /srv/dev-bulk ext4` (Samsung SSD 860 EVO, SATA). Positions per step: 1
(a turn's first token). **200 iterations per arm**; every iteration draws fresh random token ids and
re-hashes them with the real `HashPlanner`. `loadavg` during the run: `10.41 33.23 43.26` — the box
is shared and busy, which matters for the tails (see the wall-vs-CPU columns).

One step = 96 windows = 233,472 bytes requested for 48 rows of 264 B payload (4,864 B/row: 4096 B
payload window + 512 B scale sector, occasionally 8192 B when `in_slot + 256` crosses a 4 KiB
boundary — 1 row in 16 at this file's `data_base = 448`).

### (a) Synchronous cost — no compute window

| arm | p50 | p90 | p99 |
|---|---|---|---|
| batched, cold-ish ids (submit + await1 + await14) | **1.670 ms** | 2.108 | 2.828 |
| batched, same 48 rows (device-cache warm, LRU off) | 1.534 ms | 1.660 | 2.107 |
| legacy: 48 individual aligned `pread`s, serial, cold-ish | **16.852 ms** | 20.148 | 25.216 |
| legacy: 48 individual aligned `pread`s, same rows | 16.957 ms | 20.138 | 22.716 |

Batching the two layers into one submission is **10.1× faster** than the serial loader it replaces
(1.670 ms vs 16.852 ms p50) even with no compute window at all. The LRU/device-cache warm case barely
differs, because every read is `O_DIRECT`: the page cache is irrelevant by construction.

### (b)(c) t=0 submit + compute window, then await

`stall` = wall time inside `await_layer_engram(1)` at its call site = `max(0, io_complete −
compute_end)` plus await bookkeeping. It is measured per iteration, never assumed.
`crit` = the whole engram cost the caller pays at that window: `submit + await(1) + await(14)`.
`landed%` = steps whose layer 1 was already complete when `await(1)` was entered.

| arm | window | stall p50 | stall p99 | crit p50 | crit p99 | landed% |
|---|---|---|---|---|---|---|
| submit helper thread | 0.50 ms | **0.755** | 1.995 | 1.288 | 4.634 | 0.0 |
| submit helper thread | 1.00 ms | **0.013** | 0.368 | 0.501 | 0.760 | 63.5 |
| submit helper thread | 2.00 ms | **0.013** | 0.031 | 0.071 | 0.138 | 100.0 |
| `enter()` on the caller | 1.00 ms | 0.012 | 0.026 | 0.870 | 1.368 | 100.0 |
| `IOSQE_ASYNC` (io-wq) | 1.00 ms | 0.019 | 1.044 | 0.319 | 1.464 | 69.5 |

(all in ms)

**Did "stall 0.00 ms" hold?** Partly, and it is not an assumption either way:

* **0.5 ms window: NO.** The batch needs ~1.67 ms on this SATA SSD, so 0.755 ms p50 / 2.0 ms p99 of
  it lands on the critical path. The design does not hide the fetch at this window size.
* **1.0 ms window: at p50 yes, at p99 no.** 63.5 % of steps had layer 1 already in when await(1) was
  entered; stall p50 = 13 µs (0.013 ms). The remaining steps stall, and p99 is 0.368 ms.
* **2.0 ms window: YES.** 100 % of steps landed before the await; stall p50 13 µs, **p99 31 µs**, and
  the caller's whole engram cost is 0.071 ms p50 / 0.138 ms p99.

So the honest headline is: **the fetch is fully hidden (measured p99 ≈ 0.03 ms) at a 2 ms compute
window on this hardware, and at p50 from 1 ms upwards; at 0.5 ms it is not hidden at all.** The 13 µs
floor is the reap syscall + assembly of 24 rows + LRU insert, i.e. the await's own cost — not I/O.

The last three rows explain why the design is shaped the way it is. With `enter()` on the caller the
stall *looks* perfect (0.012 ms) only because the caller already paid 0.87 ms inside `submit` — the
column that catches it is `crit`. `IOSQE_ASYNC` keeps the submit short but its p99 stall is 1.0 ms
because io-wq serialises blocking reads.

### (d) LRU-hit path — 0 I/O

```
first (filling) step issued 96 reads; the 200 measured steps issued 0; zero-SQE steps: 200 of 200
submit_t0_prefetch            p50  11.7 us   (hashing + window build, no syscall to the device)
await_layer_engram(1)         p50   0.090 us  p99 0.250 us
await_layer_engram(1)+(14)    p50   0.180 us  p99 0.350 us
whole step on the caller      p50  11.85 us   p99 26.8 us
```

The requirement "await must be a no-op cost if the I/O already landed" is satisfied numerically:
**0.09 µs** to join layer 1 out of RAM, 0.18 µs for both layers. `layer1 landed before await` reads
0 % here only because the rows never went to the device at all.

### (e) pread fallback (io_uring disabled)

| arm | p50 | p90 | p99 |
|---|---|---|---|
| added critical path, window 1.00 ms | 14.77 ms | 19.74 | 36.83 |

Correct (`0 mismatches`) and still non-blocking in submit, but 96 serial blocking `pread`s are ~9×
worse than the io_uring batch. It exists so the build still runs on a box without io_uring, not as a
performance path.

### Assertions (from the canonical run, all PASS)

```
A) submit_t0_prefetch never waits for I/O (default = submit helper thread)
   wall  p50 48.9 us, p99 136.8 us, max 184.0 us      (wall includes OS preemption)
   CPU   p50 50.1 us, p99 138.2 us, max 185.2 us
   measured batch time (submit+await both layers, no window): 1.670 ms
   criterion: submit CPU p99 < batch/4 = 417 us  -> PASS
   contrast, same box, enter() on the caller: submit CPU p50 657.3 us, p99 1188.8 us
   ratio: the helper thread removes 13.1x of device wait from the caller
B) one io_uring_enter per batch: enter calls / steps = 1.000 (must be 1.000) -> PASS
C) plain READ + O_DIRECT only: no buffer registration, no fixed-buffer opcode, no
   synchronous open flag anywhere in the added translation unit (grep-verified)
D) LRU first: the LRU-hit arm above issued 0 SQEs and 0 reads on every step
```

The criterion is deliberately "submit CPU p99 < ¼ of the measured batch time" rather than an invented
microsecond count: it is the tightest bar that still proves the device wait cannot be inside `submit`.
The 50 µs of CPU is the real work (48 hash lookups via `HashPlanner`, 96 window computations through
`split_address`, dedupe, L2-ordering sort, SQE fill, hand-off).

### (f) The same benchmark, read-only, on the deployment volume (ntfs3)

`BENCHOUTPUT_NTFS3.txt`: `--rawfile $MNT/ai-active/models/tencent/hy4-flash-DFly2-B6/model.safetensors`,
four 264 MiB two-region windows inside that existing 6.24 GB file (read-only; nothing written),
`/dev/nvme2n1p2 $MNT/ai-active (ntfs3)`, 200 iterations. The bytes are not engram bytes; the I/O
pattern (48 random rows → 96 aligned windows per step) is identical.

| arm | window | stall p50 | stall p99 | crit p50 | crit p99 | landed% |
|---|---|---|---|---|---|---|
| submit helper thread | 0.50 ms | 0.640 | 1.380 | 0.962 | 1.548 | 0.0 |
| submit helper thread | 1.00 ms | 0.261 | 3.307 | 0.829 | 4.656 | 21.0 |
| submit helper thread | 2.00 ms | 0.047 | 3.568 | 1.333 | 4.411 | 58.5 |

Batched sync cost on this volume in the same run: **1.451 ms p50** (p99 1.986) — statistically the
same as the ext4/SATA volume, which is not what one expects from NVMe and is the subject of caveat 2.
`enter()` for 96 SQEs here returns in ~220 µs instead of blocking 0.7–5 ms, i.e. **this filesystem
does hand the reads to the device asynchronously** — the t=0 shape of the design is right for the
deployment target, while the ext4 mount needed the helper thread.

## 5. What data was measured, and against what

**No real Engram tensor exists on this machine.** `$MNT/ai-active` holds exactly one large
safetensors file — `models/tencent/hy4-flash-DFly2-B6/model.safetensors` (6.24 GB, a different
model) — and nothing named `engram`. `models/deepseek/` has no shard files. So the primary table is
**w19's own synthetic generator**: `gen_synthetic.py --dir syn --rows 4000000`, run with
`/srv/dev/opt/venvs/ds41-ref/bin/python`, producing a standard safetensors file with the real
tensor pair per layer (`layers.{1,14}.engram.embed.weight` F8_E4M3 `[4M,256]` and
`.scale` F8_E8M0 `[4M,8]`) — 2.11 GB, 448 `data_base`, exactly the on-disk layout the real
shard has. Hash ids come from the real `HashPlanner` over random token ids, folded into the synthetic
row count (`io_fold_rows`, 0 = identity for the real 384 M-row tables).

Coverage note: the real layer-1 table is 384,006,168 rows (98.3 GB payload) and the real layer-14
table 384,016,682 rows; the synthetic file is 4 M rows (1 GiB payload). Both are read randomly with
`O_DIRECT`, so the *pattern* is right, but the working set is 250× smaller — on real hardware, page
and TLB behaviour of a 202.8 GB table will be worse, not better.

`$MNT/ai-active` was additionally measured **read-only** with the same binary
(`--rawfile`, `BENCHOUTPUT_NTFS3.txt`, results in §4f): four 264 MiB two-region windows placed inside
that existing file, so the I/O pattern is identical even though the bytes are not engram bytes.
Nothing was written there (the code path opens `O_RDONLY`; the file's mtime is unchanged).

## 6. Caveats — read these before quoting any number

1. **The primary table (§4a–e) is not from the deployment volume.** It is from
   `/dev/sda1` (ext4, Samsung 860 EVO **SATA** SSD) against the synthetic engram-shaped table. The
   deployment volume is `/dev/nvme2n1p2` (ntfs3, INTENSO SSD); §4f is the same benchmark run there,
   read-only. Absolute latencies are not transferable between the two; the shape of the result is —
   and even that differs, see caveat 2.
2. **The deployment volume's performance swung by ~50× during this session, and I am not going to
   quote only the good number.** All of the following are real, read-only measurements of the same
   file on `$MNT/ai-active` (ntfs3, INTENSO `nvme2n1`), taken at different times during this work:

   | when | single 4 KiB `O_DIRECT` read | 64 MiB sequential `O_DIRECT` | 96-window batch (io_uring) |
   |---|---|---|---|
   | early in the session | 19–29 ms | 22–27 MB/s | 60–110 ms |
   | end of the session | 0.18–0.34 ms | 1.6 GB/s | 1.26–1.53 ms |

   In the slow state, 96 windows cost 60–110 ms and **no prefetch design can hide that behind a
   1 ms compute window** — the t=0 fetch would be a storage problem, not a scheduling problem. In the
   fast state it costs ~1.45 ms and §4f applies. The drive (a DRAM-less consumer NVMe) or something
   else on this shared box was in a degraded state early on; I could not determine which, and I did not
   have authorisation to change anything about the machine to find out. **Re-measure on the real
   deployment before sizing any compute window against these numbers.**
3. **On ext4 the kernel issues `O_DIRECT` reads inline in the submitter.** That is why the submit
   moved to a helper thread. It also means the design's premise ("submit returns immediately") is
   filesystem-dependent: it holds on ntfs3 (`enter` 30–400 µs) and does not hold on this ext4 mount.
4. **Page cache state is irrelevant here, on purpose.** Every read in every arm is `O_DIRECT`, so
   "cold" vs "warm" in this report is device cache, not page cache. `drop_caches` was **not** run: it
   is a machine-wide side effect I am not authorised to cause, and it would not change these numbers.
   The only host-RAM effect is the explicit LRU, reported separately (§4d).
5. **The box is shared and was loaded** (`loadavg` 10–45 on 24 CPUs). Wall-clock tails (p99/max) carry
   OS preemption. That is why every submit reports *thread CPU* next to wall time, and why the
   assertions use CPU time. An earlier run of the same binary at loadavg 45 showed submit wall p99
   2.2 ms with CPU p99 250 µs — same code, different neighbour load.
6. **Two 4 KiB-block windows per row is normal**, not a bug: at `data_base = 448`, one row in 16 has
   `in_slot = 4032`, so its covering window is 8192 B. That is exactly why w19's pool slot is 8192 B
   and why the arena here is 8192 B/slot. The benchmark's own first self-check run "found" this by
   mismatching 3 of 48 rows — the bug was in my *reference reader* (it read 4096 B and copied past the
   end), not in the prefetcher; it is fixed and the check now passes on both transports.
7. **Scale rounding is untouched.** `scale_align = 512` so 64 consecutive scale rows share a sector;
   with random rows, payload windows (4096 B per 256 B row) dominate. Read amplification is 18.4× the
   264 B payload — inherent to `O_DIRECT` alignment, not something this patch adds.
8. **The helper thread costs one spinning core for ~100–200 µs per step** before it sleeps, and one
   extra thread per prefetcher. On a 24-core decode host that is acceptable; on a pinned 2-core
   deployment, set `submit_on_thread = false` and accept the inline wait (or use `submit_offload`).
9. **w19's default is the fixed-buffer path.** A reviewer comparing the two must note that the plain
   READ path here is a *constraint of the target filesystem*, and that w19 reaches it by falling back
   after an `EFAULT`, while this code never attempts it at all.
10. **Not done / out of scope:** integration into the actual model loop (no GPU here, so the 0.5/1.0/
    2.0 ms windows are simulated with a busy-wait, not real layer-0 compute); no measurement against
    the real 202.8 GB tables (they are not on this machine); no multi-position (M>1) arm — the API and
    ring sizing support up to `max_positions = 8` and the code refuses a batch it cannot submit in one
    shot, but only M=1 was measured.

## 7. Exact commands

```bash
W=/srv/dev-bulk/builds/vj-ds41-1214/w32-ds41-dspark-parity-and-aql-guard/engram_t0

# 0. data: w19's generator, this venv, 4 M rows/layer -> 2.11 GB split-tensor safetensors
cd $W/b && /srv/dev/opt/venvs/ds41-ref/bin/python gen_synthetic.py --dir syn --rows 4000000
cp -p engram_hash_tables.bin syn/

# 1. patch: dry-run, then real apply, against a copy of the w19 tree
cd $W && rm -rf apply && cp -rp a apply
cd $W/apply && patch -p1 --dry-run < ../t0_engram_prefetch.patch
cd $W/apply && patch -p1           < ../t0_engram_prefetch.patch

# 2. build: the rule the patch adds, and the literal command line asked for
cd $W/apply && make t0
cd $W/apply && g++ -std=c++17 -O2 -pthread bench_t0_prefetch.cpp vj_engram_t0_prefetch.cpp \
                    vj_engram_prefill_cache.cpp vj_engram_iouring.cpp -o build/bench_t0_prefetch_gpp

# 3. run (200 iterations per arm, verbatim stdout -> BENCHOUTPUT.txt)
cd $W && ./apply/build/bench_t0_prefetch_gpp --dir $W/b/syn --iters 200 \
            > BENCHOUTPUT.txt 2> logs/bench.stderr.txt

# 4. read-only arm on the deployment volume (no engram tensor exists there)
cd $W && ./apply/build/bench_t0_prefetch_gpp --dir $W/b/syn --iters 200 --quick \
            --rawfile $MNT/ai-active/models/tencent/hy4-flash-DFly2-B6/model.safetensors \
            > BENCHOUTPUT_NTFS3.txt 2> logs/bench_ntfs3.stderr.txt

# 5. forbidden-construct check on the patch itself
grep -c IORING_OP_READ_FIXED    $W/t0_engram_prefetch.patch   # 0
grep -c IORING_REGISTER_BUFFERS $W/t0_engram_prefetch.patch   # 0
grep -c O_SYNC                  $W/t0_engram_prefetch.patch   # 0
```

`logs/VERIFY.log` records steps 1, 2 and 5 including exit codes, the byte-identity of the patched
sources with the tree the benchmark was developed in, and the line counts.
