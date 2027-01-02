# ENGRAM_SPEC.md — exact Engram format and math audit

DeepSeek-V4.1-Flash-1214 (`DeepseekV41ForCausalLM`, `deepseek_v41`) · models on `$MNT/e/models-test/deepseek-v4.1-flash-1214`
Audited: `inference/engram.py`, `inference/model.py`, `inference/convert.py`, `config.json`,
`inference/config.json`, `tokenizer.json`, `model.safetensors.index.json`.

Every number below is either read from those files, computed from them, or measured — each table
says which. Nothing here was taken on trust from the task statement; two of the task's figures are
corrected in §7.

---

## 1. What the Engram layers are

Two of the 40 decoder blocks carry an n-gram hash table instead of a dense weight:

| config key | value |
|---|---|
| `engram_layer_ids` | `[1, 14]` |
| `engram_num_embeddings` | `[384006168, 384016682]` rows |
| `engram_max_ngram_size` | `4` |
| `engram_n_heads` | `8` |
| `engram_head_dim` | `256` |
| `engram_vocab_size` | `16000000` (prime-search origin, not a table size) |
| `engram_pad_token_id` / `engram_pad_id` | `2` |
| `engram_compressed_vocab_size` | `99092` |
| `hc_mult`, `dim` | `4`, `5120` |

At every position the block looks up **`(max_ngram_size − 1) × n_heads = 24` rows per layer**, two
layers, i.e. **48 rows per generated token**, dequantizes them to a `24 × 256 = 6144`-wide vector,
and mixes that into the residual stream through a gated `wkv` projection
(`model.py:328-370`). Nothing about the table is sequential: the ids come out of a hash, so every
row is an independent random access into a ~100 GB region.

---

## 2. Exact tensors in the two shards

`model-00047-of-00048.safetensors` holds layer 1, `model-00048-of-00048.safetensors` holds layer 14
(per `model.safetensors.index.json`; both shards contain exactly six tensors and nothing else).

Shapes/dtypes are derived from `model.py` (§2.1) and confirmed to the byte by the size check in §2.3.

### 2.1 Where each shape comes from

| tensor | definition |
|---|---|
| `engram.embed.weight` | `ParallelEngramEmbedding`: `torch.empty(rows, head_dim, float8_e4m3fn)` — `model.py:307` |
| `engram.embed.scale` | same class: `torch.empty(rows, head_dim//fp8_block_size, float8_e8m0fnu)`, `fp8_block_size = 32` — `model.py:310` |
| `engram.wkv.weight` | `Linear(n_hash_cols·head_dim, dim·(hc_mult+1))` under `default_dtype = float8_e4m3fn` → `[25600, 6144]` — `model.py:343`, `219-233` |
| `engram.wkv.scale` | blocked fp8 scale of that Linear → `[ceil(25600/32), ceil(6144/32)] = [800, 192]` |
| `engram.q_weight`, `engram.k_weight` | `nn.Parameter(torch.ones(hc_mult, dim))` → `[4, 5120]` F32 (plain parameters are never cast by `convert.py`) |

`n_hash_cols = (max_ngram_size − 1) · n_heads = 24`, so `wkv` consumes `24 × 256 = 6144` floats and
emits `5120 × (4+1) = 25600` (4 Hyper-Connection copies of the key plus one shared value).

### 2.2 Predicted byte offsets

**Status of the source files.** `model-00047` and `model-00048` are **not present on this host**.
Only `model-00001…00007` exist and all but `00001`/`00002` are **truncated downloads** (their
headers describe 7.4 GB of data while the files hold 2–3.9 GB — see `tools/probe_shard.py
--verify-local`). So the offsets below are *computed* with the safetensors rule, not read out of the
real header, and the rule is verified on every local shard first.

The rule, confirmed on all seven local shards by `tools/probe_shard.py --verify-local`:

1. file = `uint64 header_len` + header JSON + data section;
2. `header_len` = the compact JSON (`{"name":{"dtype":…,"shape":[…],"data_offsets":[a,b]},…}`)
   padded up to a multiple of 8;
3. `data_offsets` are relative to the **end of the header** and are a gap-free packing of the
   tensors in header order;
4. absolute byte of a tensor = `8 + header_len + data_offsets[0]`.

Order within the shard is name-sorted — true for `model-00001` (7 tensors) and `model-00002`
(4 tensors); it can only be verified against the real 47/48 header, so §2.2 gives offsets for the
sorted order and §2.4 says how to settle it in one command.

**`model-00047-of-00048.safetensors` (layer 1)** — header 648 B, data starts at byte 656:

| tensor | dtype | shape | data_off | abs_off | bytes |
|---|---|---|---|---|---|
| `layers.1.engram.embed.scale` | F8_E8M0 | `[384006168, 8]` | 0 | **656** | 3,072,049,344 |
| `layers.1.engram.embed.weight` | F8_E4M3 | `[384006168, 256]` | 3,072,049,344 | **3,072,050,000** | 98,305,579,008 |
| `layers.1.engram.k_weight` | F32 | `[4, 5120]` | 101,377,628,352 | 101,377,629,008 | 81,920 |
| `layers.1.engram.q_weight` | F32 | `[4, 5120]` | 101,377,710,272 | 101,377,710,928 | 81,920 |
| `layers.1.engram.wkv.scale` | F8_E8M0 | `[800, 192]` | 101,377,792,192 | 101,377,792,848 | 153,600 |
| `layers.1.engram.wkv.weight` | F8_E4M3 | `[25600, 6144]` | 101,377,945,792 | 101,377,946,448 | 157,286,400 |

data bytes 101,535,232,192 · file size 101,535,232,848

**`model-00048-of-00048.safetensors` (layer 14)** — header 656 B, data starts at byte 664:

| tensor | dtype | shape | data_off | abs_off | bytes |
|---|---|---|---|---|---|
| `layers.14.engram.embed.scale` | F8_E8M0 | `[384016682, 8]` | 0 | **664** | 3,072,133,456 |
| `layers.14.engram.embed.weight` | F8_E4M3 | `[384016682, 256]` | 3,072,133,456 | **3,072,134,120** | 98,308,270,592 |
| `layers.14.engram.k_weight` | F32 | `[4, 5120]` | 101,380,404,048 | 101,380,404,712 | 81,920 |
| `layers.14.engram.q_weight` | F32 | `[4, 5120]` | 101,380,485,968 | 101,380,486,632 | 81,920 |
| `layers.14.engram.wkv.scale` | F8_E8M0 | `[800, 192]` | 101,380,567,888 | 101,380,568,552 | 153,600 |
| `layers.14.engram.wkv.weight` | F8_E4M3 | `[25600, 6144]` | 101,380,721,488 | 101,380,722,152 | 157,286,400 |

data bytes 101,538,007,888 · file size 101,538,008,552

### 2.3 The size check that validates all of it

101,535,232,192 + 101,538,007,888 = **203,073,240,080 B = 203.073 GB**, against the task's
"203.07 GB" — a match to 3 MB. That agreement is only possible if *every* dtype, shape and block
size above is right, so the model in §2.1 is confirmed even without the shards.

Of that, the two `embed` tables are **202,758,032,400 B = 202.758 GB**; the remaining 315 MB is
`wkv` + `q`/`k`.

### 2.4 Settling the offsets against the real files

```sh
python3 tools/probe_shard.py --shard /path/model-00047-of-00048.safetensors --layer 1
python3 tools/probe_shard.py --shard /path/model-00048-of-00048.safetensors --layer 14
```
prints the true `abs_off` of each of the six tensors straight out of the header. Feed
`embed.weight`'s value to `vj::TableSource::data_offset`.

---

## 3. Row layout on disk (the part the prefetcher depends on)

```
row r of a layer table, 264 bytes:
  bytes   0..255   256 × float8_e4m3fn          payload, one per head_dim element
  bytes 256..263     8 × float8_e8m0fnu         block scales, one per 32 payload elements
stride = 256 + 256/32 = 264 B      (not a power of two — this matters, see §6)
dequant: x[d] = e4m3(payload[d]) * 2^(scale[d/32] - 127)
```
`e8m0` is exponent-only: `2^(e−127)` for `e ∈ 0..254`, `e = 255` is NaN. The `f8_e8m0fnu` dtype was
read from `model.py:30` (`scale_dtype = torch.float8_e8m0fnu`), not inferred.

Consequences worth stating plainly, because they drive the whole design:

* a row is **264 B, not aligned to anything**; a table's row 0 sits at `data_offset` = an odd
  multiple of 8 (656 / 664 above), so rows are never 512- or 4096-aligned;
* therefore every row fetch is an *aligned covering window*, never an exact-size read:
  `window_off = payload_off & ~(align-1)`, `len = align_up(in_slot + 264, align)`;
* 264 B does not divide 512 or 4096, so a row can straddle two pages/blocks (probability below).

---

## 4. The hash math, exactly

### 4.1 Compressed token map (129,280 → 99,092)

`engram.build_compressed_token_map` normalizes every token's text and collapses tokens that
normalize alike, so `" The"`, `"the"` and `"THE"` hash identically. Per token id:

1. `text = backend.decode([id], skip_special_tokens=False)` — the ByteLevel decoder maps the byte
   alphabet back to bytes and does a lossy UTF-8 decode;
2. if `text` contains `U+FFFD` (a partial UTF-8 byte token) the key is the **raw vocab string**
   `id_to_token(id)`;
3. otherwise the key is the output of this normalizer chain:
   `NFKC → NFD → StripAccents → Lowercase → Replace("[ \t\r\n]+", " ") → Replace("^ $", U+E000) →
   Strip → Replace(U+E000, " ")`;
4. `key = normalized if normalized else text`; first-seen keys get sequential ids in token-id order.

Result, computed: `len(tokenizer) = 129280` → **99,092 distinct keys**, which matches
`engram_compressed_vocab_size` exactly, and `token_map[2] = 2` (the pad id survives normalization as
itself).

`engram_hash_tables.bin` carries this map as `uint32[129280]` (517,120 B, crc32 `8603b89d`).
Two independent implementations of step 1–4 were built and compared entry by entry:

| implementation | result |
|---|---|
| `tokenizers` wheel (what `engram.py` actually calls) | 129,280 → 99,092 |
| pure stdlib (`unicodedata` + `re`, no wheel) | 129,280 → 99,092 |
| **agreement** | **0 mismatched ids out of 129,280** |

### 4.2 Hash multipliers

```python
max_long          = 2**63 - 1
multiplier_bound  = max(1, (max_long // compressed_vocab_size) // 2)   # 46,539,438,283,891
g                 = np.random.default_rng(10007 * layer_id)           # PCG64, per layer
v                 = g.integers(0, multiplier_bound, size=(4,), dtype=np.int64)
multiplier        = v * 2 + 1                                          # always odd
```

Computed (numpy, reproduced bit-exactly; `numpy==1.26.4`):

| layer | multipliers (lookback 1→4) |
|---|---|
| 1 | 76632096046245, 4839876093313, 35959672319349, 73987337458391 |
| 14 | 67716810739261, 51510806800915, 30921347202721, 82619226485591 |

The doubling-and-add-one keeps them odd; the bound guarantees `token_id · multiplier < 2^63` for
`token_id < 99092`. Verified: the worst case is 9,223,278,956,977,987,071 vs `2^63−1` =
9,223,372,036,854,775,807 — a 0.001% margin, by construction. This is why every product and every
XOR accumulate stays non-negative, so `int64` and `uint64` arithmetic agree (the C++ port relies on
that and asserts it at load time).

### 4.3 Bucket moduli and offsets

For each layer, `max_ngram_size − 1 = 3` n-gram sizes × `n_heads = 8` heads = 24 columns. Column
`(g, h)` owns a prime-sized bucket range. Primes are drawn sequentially *from one global pool* and
never reused, starting at `engram_vocab_size − 1 = 15,999,999`:

| layer | first 8 primes (2-gram) | … |
|---|---|---|
| 1 | 16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183 | … last 16000463 |
| 14 | 16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627 | … last 16000889 |

48 primes total, all distinct. `offset[layer][col] = Σ moduli of lower columns`, i.e. a prefix sum,
computed as `np.cumsum([0, *sizes[:-1]])`.

**The tiling is exact**, which is a property worth relying on:

| layer | rows | Σ of the 24 moduli | equal? |
|---|---|---|---|
| 1 | 384,006,168 | 384,006,168 | yes, to the row |
| 14 | 384,016,682 | 384,016,682 | yes, to the row |

So `offset + modulus − 1 ≤ num_embeddings − 1` for every column and the ranges partition the table
with no gaps and no overlap. `HashTables::load` re-checks this on every load and refuses a blob that
violates it, along with a fresh Miller-Rabin re-derivation of all 48 primes
(`vj_engram_verify` prints `48 primes over 2 layers, 0 mismatches`).

### 4.4 Hash ids for one position

```python
for shift in 0..3:                       # shift 0 = the current token
    src      = cache[pos - shift]        # clamped at 0
    blocked |= (pos < shift) or (src == DEAD)   # DEAD = image spans; sticky
    tok[shift] = pad_id if blocked else src
for layer in {1, 14}:
    rolling = tok[0]*mult[layer][0]
    for shift in 1..3:
        rolling ^= tok[shift]*mult[layer][shift]
        for head in 0..7:
            col = (shift-1)*8 + head
            id[col] = rolling % prime[layer][col] + offset[layer][col]
```

24 ids per layer, 48 per position, in `[0, num_embeddings)`. The `cache` carries compressed ids
across the prefill/decode split, exactly like `NgramHashState.cache`. `vj::HashPlanner` is a literal
port of this; see REPORT.md §1 for the bit-exactness proof against the torch original.

---

## 5. Rows and bytes per generated token

48 row fetches per token, 288 for an `M=6` DSpark step (1 + `dspark_block_size = 5`).

A 264-byte row at a 264-byte stride crosses a 4096-byte page boundary **iff**
`(264·i mod 4096) > 4096 − 264`, i.e. with probability `263/4096 = 6.42%`. Each row therefore touches
1 page with `p = 0.9358` and 2 pages with `p = 0.0642`, expected `1 + 263/4096 = 1.06421` pages.

| quantity | 1 token (M=1) | M=6 step |
|---|---|---|
| row fetches | 48 | 288 |
| **4 KB page reads** — min / expected / max | **48 / 51.08 / 96** | **288 / 306.5 / 576** |
| 4 KB traffic — expected | 209,232 B (204.3 KiB) | 1,255,392 B (1.197 MiB) |
| useful payload | 48 × 264 = 12,672 B | 288 × 264 = 76,032 B |
| **amplification at 4096-B alignment** | **16.51×** | 16.51× |
| expected window at 512-B alignment | 512 + 263 = 775 B | 775 B |
| **amplification at 512-B alignment** | **2.94×** | 2.94× |
| 512-B traffic — expected | 37,200 B | 223,200 B |

The two amplification figures are not theoretical: `bench_engram_iouring` measures
`bytes_requested / bytes_payload` and reports **2.90–2.91× at align=512** and **16.46–16.50× at
align=4096**, matching the prediction to ~1%.

4-bit rows (136 B, REPORT.md §4) scale the payload while the window stays aligned:

| layout | row | window @512 | amp | per token @512 | per token @4096 |
|---|---|---|---|---|---|
| fp8 (today) | 264 B | 775 B | 2.94× | 37,200 B | 209,232 B |
| int4 group-32 | 136 B | 647 B | 4.76× | 31,056 B | 203,088 B |

So packing to 4 bits cuts read *bytes* by 17% at 512-B alignment and by only **3%** at 4 KB
alignment, because a 4 KB window is a full page either way. Its real payoff is footprint
(202.758 → 104.451 GB), not latency.

### 5.1 What the windows actually demand

Latency is an IOPS problem, not a bandwidth problem, because the fetches are independent:

| deadline | rows | sustained random-read IOPS required |
|---|---|---|
| all 48 inside layer 0 (~150 µs) | 48 | **320,000** |
| M=1 inside 0.15 + 1.2 ms | 48 | 35,600 |
| M=6 inside 0.15 + 1.2 ms | 288 | **213,000** |

Measured ceilings of the available devices are in REPORT.md §3; the short version is that the
SATA SSD saturates near 66–95 k IOPS and the budget NVMe near 46 k, so the 150 µs window is not
reachable without a ≥320 k IOPS device (or without cutting the row count, which the format forbids).

---

## 6. Constants the prefetcher is compiled against

| quantity | value | source |
|---|---|---|
| `n_layers` | 2 | `engram_layer_ids` |
| `n_hash_cols` (per layer) | 24 | `(max_ngram−1)·n_heads` |
| rows per layer | 384,006,168 / 384,016,682 | `engram_num_embeddings` |
| row stride | 264 B | §3 |
| payload / scales | 256 B / 8 B | `head_dim`, `head_dim/32` |
| total rows | 768,022,850 | sum |
| total table bytes | 202,758,032,400 (202.758 GB) | §3 |
| total shard bytes | 203,073,240,080 (203.073 GB) | §2.3 |
| compressed vocab | 99,092 | §4.1 |
| pad id (compressed) | 2 | §4.1 |
| multipliers | 4 per layer | §4.2 |
| primes | 24 per layer, ≥16,000,057 | §4.3 |

`engram_hash_tables.bin` (519,168 B) = 2,048 B header + 517,120 B token map, and carries
`col_prime[4][32]`, `col_offset[4][32]`, `multiplier[4][8]`, plus a crc32 of the map. The C++
loader validates magic/version/crc and every invariant in §4.3 before it will hand out a single id.

---

## 7. Where the task statement and the files disagree

1. **"203.07 GB"** is right — but it is the *pair of shards*, not the tables: the two `embed` tables
   are 202.758 GB and `wkv`+`q`/`k` add 0.315 GB. Quoting 203.07 GB as "the engram tables" is off by
   0.3 GB; quoting it as the shard total is exact.
2. **"4-bit ≈ 102 GB"** is 2.4% low: 768,022,850 rows × 136 B = **104.451 GB**. The estimate assumed
   128 B of nibbles with no per-group scale; group-32 needs 8 scale bytes per row.
3. **"4KB page reads"** is a property of the *reader*, not the format: at 4 KB alignment a 264-byte
   row costs one 4 KB read 93.6% of the time and two 6.4% of the time (48–96 per token, 51.08
   expected). Reading at 512-B alignment is legal (and measured 5.6× cheaper in bytes) because the
   NVMe logical block is 512 B.
4. The **shards are not on this host**, and the shards that are here are truncated downloads. Any
   absolute-offset number for 47/48 is therefore computed (§2.2), and §2.4 gives the command that
   replaces it with the real thing once the files land.

---

## 8. Reproducing this audit

```sh
# 1. compressed token map, primes, multipliers -> engram_hash_tables.bin
nice -n 10 .venv/bin/python tools/build_hash_tables.py

# 2. ground truth from the real engram.py under torch CPU (writes build/ref_cases.txt)
nice -n 10 .venv/bin/python tools/reference_engram.py

# 3. C++ side: re-derive the primes, replay every reference case, compare all 6048 ids
nice -n 10 ./build/vj_engram_verify

# 4. shard layout: confirm the offset rule on the local shards, predict 47/48
nice -n 10 .venv/bin/python tools/probe_shard.py --verify-local --predict

# 5. read latency of whatever volume you point it at
nice -n 10 ./build/bench_engram_iouring --bench --size-mb 256
```

Expected: `compressed vocab 99092 == config 99092`, `0 mismatched ids out of 129280`,
`48 primes over 2 layers, 0 mismatches`, `6048 ids checked, 0 mismatches`, `PASS`.
