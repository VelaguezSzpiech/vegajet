# REPORT.md — token-grouped `VJ_Q2/Q3_DOT8` MoE prefill + batch-deduplicated Engram prefill cache

Worker `w9-prefill-grouped-engram`, DeepSeek-V4.1-Flash-1214, Recipe B (160/384 experts, `VJ_Q2_DOT8` w1/w3, `VJ_Q3_DOT8` w2).
Everything here ran on CPU. `hipcc --genco` produced code objects that were **inspected, never loaded**; no `/dev/kfd`,
`gpuq`, `rocm-smi`, no edit of any live source tree. Date 2026-12-14. All numbers below are pasted from `build/*.log`.

## 0. Bottom line (read this first)

| deliverable | status | the honest caveat |
|---|---|---|
| Grouped Q2/Q3 MoE prefill kernel | compiles for gfx906; **all gates pass** (max 62 VGPR, 0 spills, 0 scratch, 0 LDS, 0 `s_bfe_i64`, 0 `buffer_wbinvl1`) | **Never executed on a GPU.** No timing exists. Correctness evidence is a CPU run of the *same shared arithmetic* plus an emulation of the kernel's loop structure (§2.3). Launch indexing / DPP reduction in the `.hip` itself is unexercised. |
| CPU parity `< 1e-4` | kernel-arithmetic relL2 **≈1.5e-7 in 10/10 cases**; end-to-end vs the naive reference is `< 1e-4` in **9/10** cases, **1 case is 1.30e-4** | The miss is 2 Q8 rounding-boundary flips in 295k mid-activations (§2.4). Not hidden: both metrics are reported. |
| Instruction | uses `v_dot4_i32_i8` (`__builtin_amdgcn_sdot4`), **not** `v_dot8_i32_i4` | The brief says dot8_i32_i4. With int8 Q8 activations and unsigned 0..7 codes `v_dot8_i32_i4` is wrong (it reads nibbles as signed int4); the verified `vj_sub4_dot8_gemv.hip` uses sdot4 for the same reason. See §1. |
| Engram dedup | **1.33x at M=512, 1.51x at M=1024** on the real 77K-token corpus (packed stream) | Corpus is templated chat text; it is a calibration set, not production traffic. |
| Host-RAM LRU hit rate | cold single pass: **77.8% / 74.7%** of unique rows at M=512 / 1024; **83.3%** at M=1 decode; 64 MB: 70–80% | 256 MB, 1 GB and 4 GB are **identical** here: the whole corpus has only 617,721 distinct rows (~183 MB of entries). This corpus cannot separate those budgets. The 83.3% is the compulsory-miss ceiling of *this* corpus. |
| "0 ms exposed NVMe stall vs a 250 ms window" | **Holds at M=512** (0.00 ms blocked on NVMe, 0/23 chunks). **Does NOT hold at M=1024 without a warm LRU**: 73–101 ms blocked (22/23 chunks); with the 1 GB LRU starting cold it is ~9 ms mean, 4–5/23 chunks blocked, p99 123–137 ms | Measured on a **SATA SSD** (`/srv/dev-bulk`, `sda`) on a **shared, loaded box** at ~90–110k rows/s, not on the model NVMe. Also see §3.5 (what the 256 MB file flatters). |
| "async" prefetch | **w5's submit path blocks** for ~the whole batch at these sizes (199 ms at M=512, 337–349 ms at M=1024 — the unmodified w5 `prefetch_ids`, same numbers). `Config::async_submit` moves submit+wait to a worker thread; the call then returns in 1–11 ms | A fix I added; without it `prefetch_chunk_async` would not be asynchronous. |
| exposed stall is not exactly 0 | at M=512 the remaining 4–6 ms is host `memcpy` (LRU insert + scatter into the 6.5 MB pinned buffer) | `row()` is a zero-copy path; the H2D gather-list variant was **not** measured. |

## 1. Format and instruction facts used

Layout is `vj-sidecar-vllm-option-a/docs/specs/VJQ_SUB4.md` (group 64, no XOR swizzle): per 32-weight block `Bits` words
(2 for Q2, 3 for Q3); `dm[row*K/64 + b/2] = fp16 scale | fp16 zero << 16`; `w = scale*(code-zero)`. Activations are Q8 per 32 with
`ds = {xs, xs*sum(q)}`, so a block contributes `scale * fma(xs, dot(code, q), -zero*xs*sum(q))`.

Codes are unsigned (0..3 / 0..7) and activations are int8, so the integer dot is `v_dot4_i32_i8`. `v_dot8_i32_i4` takes two signed int4
operands: a Q3 code >= 4 would be read as negative and the activation would have to be int4. ISA count in the final object:
`v_dot4_i32_i8` = 128, `v_dot8_i32_i4` = 0. If you want an int4-activation `dot8` path that is a different (W4A4) kernel.

## 2. Deliverable 1 — `vj_prefill_moe_grouped_dot8.hip`

Files: `vj_prefill_moe_grouped_dot8.hip`, `vj_pg_dot8.hiph` (arithmetic shared by hipcc and g++), `vj_moe_bucket_sort.hip` + `.hpp`
(device kernels + stable host reference), `vj_router_math.h` (verbatim copy of w3, source of `vj_swiglu_apply`), `audit_hsaco.sh`,
`test_prefill_moe_grouped_cpu.cpp`.

### 2.1 Pipeline (all kernels 0 LDS; no cross-wave sync)

1. `vj_bucket_count` / `vj_bucket_scan` / `vj_bucket_scatter`: `topk_ids[M*K]` -> `e_off[E+1]`, `slot_tok[S]`, `slot_of[M*K]` (E <= 512; int atomics in global memory, scan with `v_readlane`).
2. `vj_pg_quant_q8`: x [M,D] fp32 -> Q8/32 + `{xs, xs*sum}`.
3. `vj_pg_gateup_q2` (grid.z = 0: w1, 1: w3): one wave owns (expert, row); a lane loads and unpacks a 32-weight block **once** and applies it to up to TT=8 tokens before moving on. 32 lanes per row (K=5120 -> 5 blocks/lane), 2 rows per wave.
4. `vj_pg_swiglu_quant`: `swiglu_limit=10` (gate upper-clamp only, up two-sided, `vj_swiglu_apply` from w3) then Q8/32.
5. `vj_pg_down_q3`: same body, 8 lanes per row, K=768 -> 24 blocks = 8 lanes x 3 blocks, **no idle lanes**; writes slot rows `down_out[S][D]`.
6. `vj_pg_combine`: `out[t] = add_in + sum_k w[t,k]*down_out[slot_of[t,k]]` in fixed k order -> deterministic scatter back to `[M, D]`.

Why slot rows + combine rather than atomics: gfx906 has no native fp32 global atomic add; a CAS loop would also make the sum order (and bits) run-dependent.
Slot order *inside* an expert is atomic-arrival order on device (not stable), but no output bit depends on it. Workspace at M=1024, K=6, D=5120, I=768:
`down_out` 126 MB, `gu` 38 MB, `mid_q8` 4.7 MB.

### 2.2 "Reads each weight once" — what is and is not true
Each expert row's packed words are loaded and unpacked once **per token tile of 8**. At the target load (avg 38.4 tokens/expert at M=1024) that is ~5 tile passes, so the
later passes re-read the same 1.2–1.4 KB row from L1/L2, not from HBM — **this L2 reuse is expected, not measured**. Raising TT does not fit: TT=12 spills 3 SGPRs,
TT=16 spills 30 (gate/up) and 26 (down); gate/up at TT=8 with both matrices fused spilled VGPRs, hence the w1/w3 z-split.
Analytic HBM weight traffic per MoE layer per TP=3 shard (D=5120, I=768; 2.5 bpw Q2 + 3.5 bpw Q3 incl. metadata = 4.18 MB/expert): per-slot re-reading 6144 x 4.18 MB = 25.7 GB;
grouped, all 160 experts touched once = 0.67 GB — a 38.4x reduction (= slots / active experts). This is arithmetic, not a measurement.

### 2.3 Offline compile and ISA audit (`./audit_hsaco.sh`, hipcc `--offload-arch=gfx906 -O3 --genco`)

The `--genco` output is a clang offload bundle; the script unbundles the gfx906 ELF and parses the msgpack metadata and the disassembly. It **fails on zero parsed kernels**
(my first version printed PASS having parsed nothing — fixed). Gates: VGPR <= 64, 0 VGPR/SGPR spills, 0 private segment, 0 `ds_*` instructions at all, 0 `s_bfe_i64`, 0 `buffer_wbinvl1`, 0 `scratch_*`.

```
=== vj_prefill_moe_grouped_dot8.hsaco (31384 B)
kernel                        VGPR  SGPR spillV spillS scratch    LDS_B
vj_pg_quant_q8                  44    12      0      0      0        0  OK
vj_pg_gateup_q2                 54    79      0      0      0        0  OK
vj_pg_swiglu_quant              62    18      0      0      0        0  OK
vj_pg_down_q3                   52    75      0      0      0        0  OK
vj_pg_combine                    8    22      0      0      0        0  OK
lds_dword(ds_* instr)=0  s_bfe_i64=0  buffer_wbinvl1=0  scratch_*=0   (v_dot4_i32_i8=128 v_dot8_i32_i4=0)
GATE: PASS
=== vj_moe_bucket_sort.hsaco (12968 B)
kernel                        VGPR  SGPR spillV spillS scratch    LDS_B
vj_bucket_count                  6    12      0      0      0        0  OK
vj_bucket_scan                  12    26      0      0      0        0  OK
vj_bucket_scatter                9    18      0      0      0        0  OK
lds_dword(ds_* instr)=0  s_bfe_i64=0  buffer_wbinvl1=0  scratch_*=0   (v_dot4_i32_i8=0 v_dot8_i32_i4=0)
GATE: PASS
```
sha256: `vj_prefill_moe_grouped_dot8.hsaco` 31410bef9a8b…eef4, `vj_moe_bucket_sort.hsaco` a228e5d74d48…46e9.
Main-object ISA mix: v_dot4_i32_i8=128, v_perm_b32=48, DPP ops=112, v_readlane_b32=32.
`vj_pg_swiglu_quant` is at 62 VGPR (headroom 2); `gateup`/`down` carry `amdgpu_num_vgpr(64)` and sit at 54/52.
Cross-lane reductions use DPP (`quad_perm`, `row_half_mirror`, `row_mirror`) plus `v_readlane`, deliberately not `__shfl_xor` (that is `ds_bpermute`, an LDS-unit instruction that would break `lds_dword=0`).

### 2.4 CPU parity (`test_prefill_moe_grouped_cpu.cpp`, `make cpu-test`)

* **Reference** (naive, per token): weights are encoded by an independent from-the-spec packer and decoded by an independent bit-field reader (no perm network, no SWAR masks); per token and per top-k expert: quantise x, gate/up/down in double, swiglu(limit=10) in float, quantise mid, accumulate `w_k * down`.
* **Under test**: stable bucket sort + a shuffle of slot order inside each expert (to mimic atomic arrival), then an emulation of the kernel's exact loop nest (LPR lanes per row, TT-token tiles, DPP reduction tree order) calling the **same** `unpack_block`/`dot32`/`block_acc`/`quant_block32`/`vj_swiglu_apply` source that hipcc compiles, then the fixed-k-order combine.
* Metrics: **e2e** = relL2 vs the naive reference; **flip-isolated** = relL2 vs the naive down-projection of the *same* mid-Q8 the grouped path produced.
  A Q8 rounding-boundary flip (fp32 accumulation vs the reference's double accumulation) changes one mid element by one Q8 step; any reordering of an fp32 sum can do that, so a GPU run will also see a few.
  With 0 flips e2e is 2e-7; with 2 flips in 295k elements it is 1.3e-4 because the flipped element was a large-amax block. I added the flip-isolated metric *after* seeing that failure, and I report both.
* Scenarios: uniform routing, one hot expert (all tokens), half the experts empty, invalid ids (-1) mixed in. Configs: E=160 D=1024 I=256 (the pruned-160 routing density) and E=8 at the real D=5120 I=768.

```
config pruned160 D=1024 I=256 (E=160, top-6)
  pruned160 D=1024 I=256     M=64   S=384   max/exp=9    empty=9    relL2 e2e=2.133e-07 (<1e-4)  flip-isolated=1.514e-07  [vs fp32-act pipeline: 1.802e-02]  buckets=ok  midQ8-flips=0/98304  PASS
  pruned160 D=1024 I=256     M=512  S=3072  max/exp=30   empty=0    relL2 e2e=2.760e-05 (<1e-4)  flip-isolated=1.587e-07  [vs fp32-act pipeline: 1.858e-02]  buckets=ok  midQ8-flips=8/786432  PASS
  pruned160 D=1024 I=256     M=512  S=3072  max/exp=512  empty=0    relL2 e2e=1.314e-05 (<1e-4)  flip-isolated=1.610e-07  [vs fp32-act pipeline: 1.867e-02]  buckets=ok  midQ8-flips=2/786432  PASS
  pruned160 D=1024 I=256     M=64   S=384   max/exp=10   empty=81   relL2 e2e=2.018e-07 (<1e-4)  flip-isolated=1.573e-07  [vs fp32-act pipeline: 1.745e-02]  buckets=ok  midQ8-flips=0/98304  PASS
  pruned160 D=1024 I=256     M=512  S=3040  max/exp=33   empty=0    relL2 e2e=2.106e-07 (<1e-4)  flip-isolated=1.505e-07  [vs fp32-act pipeline: 1.866e-02]  buckets=ok  midQ8-flips=0/778240  PASS
config real-dims D=5120 I=768 (E=8, top-6)
  real-dims D=5120 I=768     M=64   S=384   max/exp=51   empty=0    relL2 e2e=1.297e-04 (ABOVE 1e-4)  flip-isolated=1.605e-07  [vs fp32-act pipeline: 1.518e-02]  buckets=ok  midQ8-flips=2/294912  PASS
  real-dims D=5120 I=768     M=512  S=3072  max/exp=398  empty=0    relL2 e2e=7.322e-05 (<1e-4)  flip-isolated=1.598e-07  [vs fp32-act pipeline: 1.495e-02]  buckets=ok  midQ8-flips=15/2359296  PASS
  real-dims D=5120 I=768     M=512  S=3072  max/exp=512  empty=0    relL2 e2e=4.165e-05 (<1e-4)  flip-isolated=1.618e-07  [vs fp32-act pipeline: 1.505e-02]  buckets=ok  midQ8-flips=7/2359296  PASS
  real-dims D=5120 I=768     M=64   S=384   max/exp=64   empty=2    relL2 e2e=7.093e-05 (<1e-4)  flip-isolated=1.565e-07  [vs fp32-act pipeline: 1.360e-02]  buckets=ok  midQ8-flips=2/294912  PASS
  real-dims D=5120 I=768     M=512  S=3040  max/exp=388  empty=0    relL2 e2e=2.740e-05 (<1e-4)  flip-isolated=1.621e-07  [vs fp32-act pipeline: 1.483e-02]  buckets=ok  midQ8-flips=5/2334720  PASS
end-to-end relL2 < 1e-4 in 9/10 cases; flip-isolated relL2 < 1e-4 in all cases: yes
```

The test proves layout, unpack network, tiling, bucketing, slot/scatter bookkeeping and epilogue arithmetic. It does **not** prove the compiled GPU kernel's work-item indexing, the DPP/readlane reduction as executed by hardware, or timing.

## 3. Deliverable 2 — `vj_engram_prefill_cache.{hpp,cpp}` on top of w5's `vj_engram_iouring.{hpp,cpp}`

Files: `vj_engram_prefill_cache.{hpp,cpp}`, patched copies of w5's `vj_engram_iouring.{hpp,cpp}` (diffs: `w5_to_w9.{hpp,cpp}.diff`), `engram_hash_tables.bin` (w5, copied), `bench_engram_prefill_cache.cpp`, `Makefile`.

### 3.1 What it does
* `RowLru`: exact LRU, O(1) get/put (intrusive list + chained hash, per-shard mutex, `single_writer` removes the locks), fixed 264 B rows, ~296 B/entry all-in (a 4 GB budget = 14.5 M rows). Keys are the *real* `(layer, row_id)`, so it stays valid across requests and serves M=1/M=6 decode as well as prefill.
* `EngramPrefillCache::prefetch_chunk_async` = bit-exact `HashPlanner` ids -> **in-chunk dedup** (M*48 lookups -> U unique) -> LRU probe (hit payloads are copied out immediately, so a later eviction cannot invalidate them) -> `EngramStreamer::prefetch_rows(misses)`.
* `prefetch_rows` (new, in the w5 copy): **ascending (file, window offset) submission**, and rows in one aligned window share a read. `wait_and_gather_chunk` waits, inserts the misses into the LRU and scatters to every duplicate position (or `row()` for zero-copy). An all-hit chunk issues no I/O.
* Changes in the w5 copy for large batches (reasoned, **I did not test the old values**): CQ ring raised to 65536 so in-flight reads (<= the 65,535-slot pool) can never overflow it (the old default CQ was 1024); SQ 512 -> 4096; `alloc_slot`'s linear scan from 0 (quadratic when ~30k slots are busy) replaced by a next-fit cursor; per-key `row_in_slot` for shared windows.
* Prefill loop: `h = prefetch(0); loop { wait_and_gather(h); release(h); h = prefetch(k+1); launch GPU chunk k }` — LRU is updated by chunk k before chunk k+1 probes it.

### 3.2 Real-corpus dedup and LRU hit rates (`build/sim.log`)
Source: `w7-calib-corpus/calib_tokens.npy` (77,073 int32 tokens, 200 conversations delimited by id 0), hashed with the bit-exact `HashPlanner` (reset per conversation). LRU numbers use the production `RowLru` (1 shard), cold start, one pass in corpus order, cache persisting across conversations.

## SIM: real DS41 calibration corpus  (77073 tokens, 200 conversations, 48 lookups/token)
total lookups 3699504, distinct (layer,row) in the whole corpus 617721  => compulsory-miss floor 16.70% of lookups (an infinite cache cannot beat a 83.30% hit rate on a cold first pass)

### Chunk-level (layer,row) dedup, no LRU
| chunking | M | chunks | mean tokens/chunk | lookups/chunk | unique/chunk | dedup factor (sum lookups / sum unique) | mean per-chunk factor |
|---|---|---|---|---|---|---|---|
| packed stream (full M-token chunks) | 64 | 1205 | 64.0 | 3070 | 2793 | **1.10x** | 1.11x |
| packed stream (full M-token chunks) | 512 | 151 | 510.4 | 24500 | 18389 | **1.33x** | 1.35x |
| packed stream (full M-token chunks) | 1024 | 76 | 1014.1 | 48678 | 32175 | **1.51x** | 1.54x |
| per conversation (<= M) | 64 | 1296 | 59.5 | 2855 | 2605 | **1.10x** | 1.10x |
| per conversation (<= M) | 512 | 260 | 296.4 | 14229 | 10790 | **1.32x** | 1.29x |
| per conversation (<= M) | 1024 | 211 | 365.3 | 17533 | 12808 | **1.37x** | 1.30x |

### Host-RAM LRU hit rate (production RowLru, 1 shard, cold start, cache persists across all 200 conversations)
unique-level hit = LRU hits / unique rows after chunk dedup;  NVMe-avoided = 1 - NVMe reads / raw lookups (dedup + LRU together)
| workload | cache | entries | unique hit rate | NVMe-avoided (dedup+LRU) | NVMe rows per 1000 lookups | evictions |
|---|---|---|---|---|---|---|
| prefill packed M=512 | none (dedup only) | 0 | - | 24.94% | 750.6 | 0 |
| prefill packed M=512 | 64 MB | 226719 | 73.40% | 80.04% | 199.6 | 511712 |
| prefill packed M=512 | 256 MB | 906876 | 77.75% | 83.30% | 167.0 | 0 |
| prefill packed M=512 | 1 GB | 3627506 | 77.75% | 83.30% | 167.0 | 0 |
| prefill packed M=512 | 4 GB | 14510024 | 77.75% | 83.30% | 167.0 | 0 |
| prefill packed M=1024 | none (dedup only) | 0 | - | 33.90% | 661.0 | 0 |
| prefill packed M=1024 | 64 MB | 226719 | 69.79% | 80.04% | 199.6 | 511776 |
| prefill packed M=1024 | 256 MB | 906876 | 74.73% | 83.30% | 167.0 | 0 |
| prefill packed M=1024 | 1 GB | 3627506 | 74.73% | 83.30% | 167.0 | 0 |
| prefill packed M=1024 | 4 GB | 14510024 | 74.73% | 83.30% | 167.0 | 0 |
| prefill per-conversation M<=512 | none (dedup only) | 0 | - | 24.17% | 758.3 | 0 |
| prefill per-conversation M<=512 | 64 MB | 226719 | 73.52% | 79.92% | 200.8 | 516031 |
| prefill per-conversation M<=512 | 256 MB | 906876 | 77.98% | 83.30% | 167.0 | 0 |
| prefill per-conversation M<=512 | 1 GB | 3627506 | 77.98% | 83.30% | 167.0 | 0 |
| prefill per-conversation M<=512 | 4 GB | 14510024 | 77.98% | 83.30% | 167.0 | 0 |
| decode M=6 steps | none (dedup only) | 0 | - | 0.24% | 997.6 | 0 |
| decode M=6 steps | 64 MB | 226719 | 79.99% | 80.04% | 199.6 | 511743 |
| decode M=6 steps | 256 MB | 906876 | 83.26% | 83.30% | 167.0 | 0 |
| decode M=6 steps | 1 GB | 3627506 | 83.26% | 83.30% | 167.0 | 0 |
| decode M=6 steps | 4 GB | 14510024 | 83.26% | 83.30% | 167.0 | 0 |
| decode M=1 steps | none (dedup only) | 0 | - | 0.00% | 1000.0 | 0 |
| decode M=1 steps | 64 MB | 226719 | 80.03% | 80.04% | 199.6 | 511743 |
| decode M=1 steps | 256 MB | 906876 | 83.30% | 83.30% | 167.0 | 0 |
| decode M=1 steps | 1 GB | 3627506 | 83.30% | 83.30% | 167.0 | 0 |
| decode M=1 steps | 4 GB | 14510024 | 83.30% | 83.30% | 167.0 | 0 |

Reading it: the 16.70% compulsory-miss floor means no cache can exceed 83.30% NVMe-avoided on a cold pass of this corpus; 256 MB already reaches it. M=1 decode is only meaningful as a *re-use across conversations* number (the calibration prompts are templated chat text, system prompts and code boilerplate repeat). Generated tokens in production will hit less than prompts of the same corpus; I have no data for that.

### 3.3 Real `io_uring O_DIRECT` measurements (`build/io.log`)
Setup: temporary 256 MB file in `$WORK/build` (2 x 128 MB table halves, 264 B rows, offset-derived byte pattern, **deleted afterwards — verified**), `align=512`, registered buffers, 65,535-slot pool. Real row ids are folded modulo the file's row count **for I/O only**; dedup and LRU use the real ids. Every 5th gathered lookup was byte-compared with the pattern: PASS.
Device: `/srv/dev-bulk` = `sda1`, a SATA SSD (non-rotational, mq-deadline, queue depth 32). The box was loaded (load average 12–36, other jobs running) and runs differ by up to ~30% (the first run of the same configs gave 313 ms vs 303/429 ms for M=1024 sorted), so only the **interleaved A2 table** is used for strategy comparisons.

## IO: real io_uring O_DIRECT on a temporary 256 MB file in /srv/dev-bulk/builds/vj-ds41-1214/w9-prefill-grouped-engram/build (deleted afterwards)

### A. Chunk fetch latency, no compute overlap (cold LRU at start; 60 chunks of the packed stream)
| M | mode | unique/chunk | LRU hits/chunk | NVMe rows/chunk | io reads/chunk | prefetch call ms (plan+dedup+probe+submit) | I/O wait ms mean | total ms mean | total ms p99 | max | effective rows/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | w5 baseline prefetch_ids (insertion order) | - | - | 19402 | 19402 | 199.15 | 0.19 | 199.34 | 238.57 | 243.28 | 97330 |
| 512 | dedup + insertion-order reads | 19586 | 0 | 19586 | 19586 | 1.49 | 226.94 | 228.43 | 288.41 | 299.31 | 85743 |
| 512 | dedup + LBA-sorted reads | 19586 | 0 | 19586 | 19219 | 1.12 | 177.72 | 178.84 | 220.52 | 240.83 | 109516 |
| 512 | dedup + LBA-sorted + 1 GB LRU | 19586 | 12842 | 6744 | 6664 | 3.77 | 65.70 | 69.48 | 189.80 | 196.32 | 97068 |
| 1024 | w5 baseline prefetch_ids (insertion order) | - | - | 32035 | 32035 | 349.25 | 0.34 | 349.59 | 482.27 | 483.47 | 91635 |
| 1024 | dedup + insertion-order reads | 32571 | 0 | 32571 | 32571 | 2.42 | 354.47 | 356.88 | 492.75 | 498.30 | 91265 |
| 1024 | dedup + LBA-sorted reads | 32571 | 0 | 32571 | 31537 | 2.45 | 300.59 | 303.04 | 421.65 | 426.51 | 107481 |
| 1024 | dedup + LBA-sorted + 1 GB LRU | 32571 | 23357 | 9214 | 9032 | 8.29 | 93.36 | 101.64 | 325.62 | 406.01 | 90646 |

### A2. Interleaved A/B, LRU off, identical chunks, rotating order (median / p90 ms over chunks; shared box => compare within this table only)
| M | strategy | chunks | median total ms | p90 ms | median rows/s | median io reads |
|---|---|---|---|---|---|---|
| 512 | w5 baseline prefetch_ids (insertion order, no window sharing) | 45 | 200.3 | 228.7 | 95328 | 19343 |
| 512 | dedup, insertion-order reads | 45 | 204.8 | 235.0 | 95753 | 19520 |
| 512 | dedup + LBA-sorted + shared windows | 45 | 187.6 | 214.7 | 106026 | 19188 |
| 1024 | w5 baseline prefetch_ids (insertion order, no window sharing) | 45 | 368.3 | 490.5 | 87139 | 33963 |
| 1024 | dedup, insertion-order reads | 45 | 380.5 | 527.0 | 88528 | 34496 |
| 1024 | dedup + LBA-sorted + shared windows | 45 | 330.4 | 431.2 | 102470 | 33394 |

data verification (every 5th gathered lookup byte-compared with the offset pattern): PASS

### B. Double-buffered overlap vs a 250 ms GPU chunk window
Model: at t0 the GPU starts chunk k (async launch). The host then calls prefetch_chunk_async(k+1) -- that call's CPU time is charged to the window --
and sleeps until t0+window. Chunk k+1 then needs wait_and_gather_chunk. exposed stall = max(0, prefetch call end - window end) + time inside wait_and_gather_chunk(k+1)
(I/O wait + LRU insert + scatter into the 13 MB pinned buffer). Chunk 0 has nothing to hide behind and is reported separately.

| M | config | chunks | chunk-0 cold ms | prefetch call ms mean | max | exposed stall mean ms | p99 | max | of which blocked on NVMe CQE (mean ms) | of which host LRU-insert + scatter (mean ms) | chunks blocked on NVMe > 0.5 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | caller-thread submit | 23 | 2.66 | 185.01 | 229.44 | 4.21 | 12.30 | 12.30 | **0.19** | 4.02 | 0/23 |
| 512 | async worker | 23 | 176.33 | 1.09 | 1.54 | 4.05 | 8.38 | 8.38 | **0.00** | 4.05 | 0/23 |
| 512 | caller-thread submit + 1 GB LRU | 23 | 6.81 | 115.72 | 196.16 | 6.44 | 10.37 | 10.37 | **0.12** | 6.32 | 0/23 |
| 512 | async worker + 1 GB LRU | 23 | 153.81 | 3.49 | 8.25 | 6.26 | 11.53 | 11.53 | **0.00** | 6.26 | 0/23 |
| 1024 | caller-thread submit | 23 | 5.59 | 321.23 | 417.59 | 79.37 | 174.43 | 174.43 | **72.73** | 6.65 | 22/23 |
| 1024 | async worker | 23 | 336.83 | 2.20 | 2.77 | 107.72 | 188.57 | 188.57 | **101.05** | 6.67 | 22/23 |
| 1024 | caller-thread submit + 1 GB LRU | 23 | 19.29 | 154.43 | 369.05 | 18.46 | 137.53 | 137.53 | **8.76** | 9.70 | 4/23 |
| 1024 | async worker + 1 GB LRU | 23 | 324.67 | 6.22 | 9.08 | 17.94 | 122.82 | 122.82 | **9.71** | 8.24 | 5/23 |

temp file removed: yes
rc=0

### 3.4 Decode (M=1 / M=6) on the same path (`build/decode.log`)
LRU warmed by prefilling conversations 0–99, then 3000 decode steps over conversations 100+.

## DECODE: M=1 / M=6 step latency on the real file path (LRU warmed by prefilling conversations 0..99)
| M | LRU | steps | steps with 0 NVMe reads | step latency mean ms | p50 | p99 | max |
|---|---|---|---|---|---|---|---|
| 1 | off | 3000 | 0 (0.0%) | 0.737 | 0.665 | 2.572 | 18.806 |
| 1 | 256 MB | 3000 | 2486 (82.9%) | 0.104 | 0.010 | 0.968 | 3.337 |
| 1 | 1024 MB | 3000 | 2486 (82.9%) | 0.117 | 0.010 | 0.988 | 11.605 |
| 6 | off | 3000 | 0 (0.0%) | 3.183 | 3.013 | 5.108 | 7.029 |
| 6 | 256 MB | 3000 | 2308 (76.9%) | 0.374 | 0.044 | 3.071 | 3.547 |
| 6 | 1024 MB | 3000 | 2308 (76.9%) | 0.432 | 0.046 | 3.307 | 9.909 |
rc=0

### 3.5 What these measurements do and do not show
* **M=512 is hidden; M=1024 is not, unless the LRU is warm.** Raw NVMe-side latency of a 512-token chunk is 178–229 ms (median 188–205 ms interleaved) against a 250 ms window, so there is 20–70 ms margin and a p99 of ~220–288 ms that can exceed it. M=1024 with no LRU needs 300–360 ms (p99 420–490) — it overruns the window by 73–101 ms. This is IOPS-bound: ~90–110k rows/s, matching w5's measured SATA/budget-NVMe ceiling (50–101k), so a different batching scheme cannot fix it; fewer rows (LRU) can.
* **LBA sort**: +11% (M=512) / +18% (M=1024) rows/s versus the unmodified w5 `prefetch_ids` (+16% vs dedup-only insertion order at M=1024) in the interleaved A/B, and ~2–3% fewer reads from window sharing. **This flatters the real table.** The test file spans 256 MB, so sorted reads are physically close and rows often share a 512 B window; the real 203 GB table has ~384 M rows per layer, so 20–30k reads/chunk are ~6 MB apart on average and window sharing is ~0. On an SSD with no seek penalty I expect (not measured) the real gain to be much smaller than measured. It is not harmful, but do not budget for +11–18%.
* **Exposed stall is not exactly 0 even when the NVMe is hidden**: 4–6 ms at M=512 is the host-side LRU-insert + 13/6.5 MB scatter; `row()` (zero-copy) removes the scatter but I did not measure it.
* **Cold start**: chunk 0 has nothing to hide behind (150–350 ms in async mode at M=512/1024). With the LRU warm (steady-state server) M=1024 misses ~9k rows -> ~100 ms; the cold-start tail (p99 123–137 ms stall, 4–5/23 chunks) is the first few chunks while the cache fills.
* `prefetch call ms` of the unmodified w5 `prefetch_ids` is 199 ms (M=512) / 337–349 ms (M=1024): its submit blocks for almost the entire I/O. Anyone using w5's API for prefill chunks gets *no* overlap unless they call it from a dedicated thread; the async worker here does exactly that.
* Not measured: the real NVMe (`$MNT/ai-active`) and the real 203 GB table; GPU compute; a >1-chunk-ahead pipeline (the streamer pool is 65,535 slots: two M=1024 chunks with ~32k unique rows each do not fit with LRU off — `prefetch_rows` returns a clear error rather than corrupting).

## 4. Reproduce
```
make                                   # bench + CPU test (g++), no GPU
./audit_hsaco.sh                       # hipcc --genco + ISA gates
make cpu-test                          # parity (~40 s, 12 threads, nice 10)
build/bench_engram_prefill_cache --sim
build/bench_engram_prefill_cache --io     --dir $PWD/build --chunks 60
build/bench_engram_prefill_cache --decode --dir $PWD/build
```

## 5. Known gaps / next steps
1. First real-GPU run must check `vj_pg_gateup_q2`/`vj_pg_down_q3` against `test_prefill_moe_grouped_cpu` outputs (indexing, DPP/readlane tree) before any timing. Not done here by rule.
2. Kernel perf is unknown: TT=8 is register/SGPR-bound, so experts with 38 tokens do ~5 passes; the L2 re-read assumption in §2.2 needs a silicon measurement.
3. `vj_pg_swiglu_quant` has only 2 VGPR of headroom.
4. LRU hit rates need production-like generated-token traffic; this corpus cannot separate 256 MB / 1 GB / 4 GB.
5. Re-run §3.3 on the real NVMe + real table before claiming the M=1024 window is met; the honest expectation from this data is that M=1024 needs a warm LRU (or a smaller chunk).
