# 32K DSpark Draft-Head Shortlist -- DeepSeek-V4.1-Flash-1214 on 3x MI50 (gfx906)

Offline work only: CPU python + `hipcc --offload-arch=gfx906` compile-only + CPU kernel emulation.
No GPU was executed, `/dev/kfd` / `gpuq` / `rocm-smi` were not touched, and no live tree was edited.
Every file here lives in `w21-dspark-32k-shortlist`.

| deliverable | file | state |
|---|---|---|
| shortlist builder | `build_dspark_shortlist.py` -> `dspark_shortlist_32k.bin`, `shortlist_report.json` | exact 32,768 ids, TP=3 split 10923/10923/10922, round-trip verified |
| shortlist argmax wrapper | `vj_dspark_shortlist_argmax.hip` + `test_shortlist_parity.cpp` | compiles clean, all 8 parity cases pass |
| HSACO audit | `audit_hsaco.py` -> `build/AUDIT.md`, `build/audit.json` | all 9 gates pass |
| savings model | `sim_shortlist_savings.py` -> `savings.json` | -1.933 ms/step on the sim's full-vocab gen2 baseline (+18.3..+23.6 tok/s); the brief's -1.7 ms / +25..35 tok/s reproduced exactly, and its baseline assumption identified (section 4) |
| one-command rebuild | `./build.sh all` | compile + audit + parity + shortlist + savings |

**The idea in one paragraph.** The DSpark drafter runs the shared LM head five times per draft block (one per
Markov step, `model.py:1140`). The draft tokens are only *proposals*: w6's verifier argmaxes over the full 129,280
vocabulary and performs the greedy accept, so shrinking what the *drafter* can propose cannot change the output --
a proposal outside the shortlist simply never gets accepted. Cutting the drafter to 32,768 rows makes the draft
LM-head traffic `129280/32768 = 3.9453x` smaller, and the 8-byte BAR0 mailbox word keeps carrying a **global** token
id, so `vj_verify_resolve_accept()` and its losslessness argument are untouched.

---

## 1. The shortlist (`dspark_shortlist_32k.bin`)

Built from `tokenizer.json` (sha256 `c90dfa01249db1be...`, vocab 129,280 = 128,000 base + 1,280 added) and
`w7/calib_tokens.npy` (77,073 tokens, 3,237 unique, 5 domains).

**The BPE-rank premise was verified, not assumed.** The base vocabulary is 3 specials (ids 0..2) + the 256
byte-encoder tokens (3..258) + 127,741 merges. Every merge `rank` maps to exactly one id: `id = 259 + rank`,
checked over all 127,741 merges with **0 mismatches**. So ascending id *is* the merge-rank order, and in a
frequency-greedy trained BPE that is the global frequency inventory -- which is what makes the fill generalise
beyond the calibration set.

### Tier composition (priority order, all pinned before any rank fill)

| tier | listing | new ids | cumulative | share of calib tokens |
|---|--:|--:|--:|--:|
| T0 ids 0..258: 3 base specials + 256 UTF-8 byte-fallback tokens | 259 | 259 | 259 | 18.71% |
| T1 added tokens, `special=true` (1,229: `<|begin/end_of_sentence|>`, `<|begin/end_of_thinking|>`, the DSML tool-call block `tool_calls_begin`..`tool_sep`, repo/file framing, image/box/ref/search/fim...) | 1,229 | 1,226 | 1,485 | 0.73% |
| T2 added tokens, `special=false` (54: table/markup/placeholder ids) | 54 | 54 | 1,539 | 2.91% |
| T3 unique ids of the 77K 5-domain corpus | 3,237 | 3,143 | 4,682 | 100.00% |
| T4 BPE merge-rank fill, ascending id | -- | 28,086 | **32,768** | -- |

All **12** DSML / tool-call control tokens (ids 128,806..128,841) are asserted present **by name** (`dsml_tool`),
not merely covered by the generic specials tier -- the drafter emits them constantly in agentic turns, and a
shortlist that dropped one would make the tool protocol unrepresentable.

`0..258` rather than `0..255`: in this tokenizer the 256 byte-fallback ids sit at **3..258**, with the three base
specials at 0..2 inside the same block. Pinning `0..255` would have left 256..258 (byte tokens `\\xc5\\x81`,
`\\xc5\\x82`, `\\xc5\\x83`) evictable, so `range(0, first_merge_id)` is used -- `first_merge_id` is computed from the
file and then verified merge-by-merge.

Total pinned before fill = 4,682, i.e. 14.3% of the shortlist is unconditional and 85.7% is frequency-ordered.

### File layout (little-endian, 779,392 B)

| offset | section | size |
|---|---|---|
| 0 | 128-B header: magic `DSPK`, version 1, vocab 129,280, n 32,768, n_ranks 3, header bytes, rank offsets 0/10923/21846, rank counts 10923/10923/10922, first_merge_id 259, added-token counts, body bytes | 128 B |
| 128 | **A** `uint32[32768]` sorted global token ids | 131,072 B |
| 131,200 | **B** `uint32[129280]` inverse map, global id -> shortlist position, `0xFFFFFFFF` = absent (96,512 absent) | 517,120 B |
| 648,320 | **C** TP=3 shard tables, per-rank `uint32[n_rank]` local-row -> global-id | 131,072 B |

Verified independently of the builder: sorted and unique, all ids < 129,280, `inverse[ids] == 0..32767`, the three
shard tables concatenate to section A, and every one of the 259 byte/control ids plus all 1,280 ids in
128,000..129,279 are present.

Per-rank draft LM-head row counts and the FP8 bytes they stream:

| rank | rows | global id range | contiguous runs | FP8 rows bytes | bf16 rows bytes |
|---|--:|---|--:|--:|--:|
| 0 | 10,923 | 0 .. 10,922 | 1 | 55,925,760 | 111,851,520 |
| 1 | 10,923 | 10,923 .. 21,845 | 1 | 55,925,760 | 111,851,520 |
| 2 | 10,922 | 21,846 .. 129,279 | 797 | 55,920,640 | 111,841,280 |

Rank 2 owns the sparse pinned tail, so its rows are 797 contiguous runs instead of 1. That costs no bytes -- every
row is a full `D x 1 B` read either way -- it only affects DRAM page locality there.

---

## 2. Token coverage (5 domains + held-out)

### In-sample, `w7` 77,073 tokens (these ids selected part of the shortlist)

| domain | tokens | token coverage | unique ids | unique coverage |
|---|--:|--:|--:|--:|
| repo_coding | 22,359 | **100.000%** | 1,696 | 100.000% |
| terminal_devops | 12,397 | **100.000%** | 773 | 100.000% |
| math_reasoning | 8,300 | **100.000%** | 310 | 100.000% |
| tool_json | 27,514 | **100.000%** | 621 | 100.000% |
| general_prose | 6,503 | **100.000%** | 715 | 100.000% |
| **all 5** | **77,073** | **100.000%** | **3,237** | **100.000%** |

### Leakage-controlled held-out split (honest test of the *algorithm*, not the pins)

Shortlist rebuilt from the first 160 conversations (46,931 tokens); scored on the 40 conversations (30,142 tokens)
it never saw:

| domain | held-out token coverage | unique-id coverage |
|---|--:|--:|
| repo_coding | 99.350% | 97.025% |
| terminal_devops | 99.924% | 99.594% |
| math_reasoning | 100.000% | 100.000% |
| tool_json | 99.827% | 98.748% |
| general_prose | 99.803% | 99.119% |
| **all** | **99.701%** | **98.133%** |

### Held-out REAL code / markup / prose (never in the calibration corpus)

Tokenised with the real tokenizer. These files are genuine artifacts (w6's kernels, the model's own `model.py`).

| kind | file | tokens | token coverage | unique-id coverage | ids missed |
|---|---|--:|--:|--:|--:|
| code | `vj_verify_tropical_argmax_tp3.hip` | 6,181 | **91.619%** | 80.689% | 157 |
| code | `dspark_ref.py` | 4,830 | **87.598%** | 76.891% | 220 |
| code | `inference/model.py` | 17,223 | **86.826%** | 76.801% | 380 |
| prose | `DSPARK_SPEC.md` | 5,851 | **90.925%** | 80.325% | 266 |
| prose | `chat_template.jinja` | 5,181 | **88.381%** | 84.426% | 95 |
| prose | `README.md` | 1,649 | **85.506%** | 78.700% | 118 |
| | **all 40,915 tokens** | | **88.4%** | | |

**Read this number correctly.** Flat token coverage understates drafter reach, because a *miss* is a hapax in the
long tail while an argmax is by construction a high-probability token. Coverage by frequency strata of the same
40,915 real-text tokens:

| ids seen | ids | coverage | share of tokens |
|---|--:|--:|--:|
| 101..1000x | 55 | **96.36%** | 32.91% |
| 11..100x | 604 | 83.61% | 42.17% |
| 1..10x | 2,882 | 70.92% | 19.31% |

and by frequency rank: top-50 ids = **96.00%** covered (36.70% of tokens), top-100 = **95.00%** (47.04%),
top-500 = 86.80% (75.73%), top-2000 = 77.20%. The shortlist covers the frequent core that carries the argmax and
misses the hapax tail.

### Size / coverage trade-off (same algorithm, other sizes, on the same 40,915 real-text tokens)

| N | ratio | hip kernel | python_reference | model.py | markdown | jinja |
|--:|--:|--:|--:|--:|--:|--:|
| 16,384 | 7.89x | 85.36% | 80.27% | 80.07% | 83.27% | 82.80% |
| 24,576 | 5.26x | 87.70% | 84.55% | 84.64% | 87.93% | 86.28% |
| **32,768** | **3.95x** | **91.62%** | **87.60%** | **86.83%** | **90.92%** | **88.38%** |
| 49,152 | 2.63x | 95.66% | 91.49% | 91.08% | 93.68% | 95.70% |
| 65,536 | 1.97x | 97.10% | 94.18% | 94.01% | 95.51% | 96.56% |
| 98,304 | 1.32x | 98.69% | 97.39% | 98.32% | 98.43% | 99.05% |

The curve is smooth: 32K buys 3.95x for 88% flat coverage, 64K buys 1.97x for 95%.

---

## 3. Shortlist-aware tropical argmax (`vj_dspark_shortlist_argmax.hip`)

A clean extension of `w6-dspark-m6/vj_verify_tropical_argmax_tp3.hip`: same weight-major bf16 shard GEMV, same
wave64 `(max, argmax)` reduction, same 8-byte BAR0 mailbox publication -- but it streams the rank's 32,768-shortlist
rows and converts the winning **local row to a GLOBAL token id** through `rowmap[]` before packing the word.

```c
// publication (unchanged word format: hi32 = order-preserving float key, lo32 = 0xffffffff - global_id)
const uint32_t gid = a.rowmap[row];                       // local shard row -> global token id
best[m] = pack_tropical(v, gid);                          // global id in the low half
__hip_atomic_store(&a.mail[q][m * 3 + a.rank], word, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
```

Three properties make it safe:

* **Global id, never the local row.** `tropical_max` breaks value ties with `0xffffffff - id`, so a local row index
  would silently change which token wins a tie depending on a rank's row layout. Parity case D proves the smaller
  global id wins both within a rank (id 900 at a lower row than id 5) and across ranks (rank 0 gid 7 vs rank 2 gid 3).
* **Row indirection, not pointer arithmetic.** `rowmap[row]` instead of `slist[pos0 + row]`, so a future per-rank
  row permutation (grouping rows by quant block, say) needs no kernel change. One dword global load per wave row.
* **Gumbel noise keyed by the global id** (`uniform_open01(seed, m, gid)`), so the same token id draws the same
  noise on any rank and in any row order -- parity case E. That keeps sampled drafting rank-invariant.

Two entry points, both 256 threads (4 waves, 1 shard row per wave, 4 rows per block):

| kernel | role |
|---|---|
| `vj_dspark_shortlist_argmax_bf16_m6` | fused: dots -> tropical argmax -> 3-rank mailbox (Gumbel if `inv_t > 0`) |
| `vj_dspark_shortlist_gemv_bf16_m6` | non-fused: materialises `logits[m][row]` so a caller can add the Markov bias first |

Integration: nothing in w6 changes. `vj_wm_union_gemv_fp4_m6`, `vj_wm_swiglu_route` and
`vj_verify_resolve_accept` are used as-is; the resolver's 3-word max still yields a global id in [0, 129280) and its
`d_k == target[k]` comparison is unchanged. The `M` width still comes from `DraftCtl::n_keep` (device-resident).
The control block is byte-identical to w6's `VerifyCtl` (`static_assert(sizeof == 76)`).

### HSACO audit (`hipcc --offload-arch=gfx906 -O3 --genco`, compile-only)

| kernel | VGPR | SGPR | LDS B | scratch B/lane | spills v/s | waves/SIMD | `.text` B |
|---|--:|--:|--:|--:|--:|--:|--:|
| `vj_dspark_shortlist_gemv_bf16_m6` | 43 | 40 | 12,288 | 0 | 0/0 | 5 | 12,380 |
| `vj_dspark_shortlist_argmax_bf16_m6` | 45 | 56 | 12,488 | 0 | 0/0 | 5 | 12,380 |

| gate | required | measured |
|---|---|---|
| `.text` | <= 24,576 B | **12,380 B** |
| VGPR | <= 64 | **45** |
| scratch | 0 B/lane | **0** |
| VGPR/SGPR spills | 0 / 0 | **0 / 0** |
| `lds_dword` (`ds_read/write_b32`, `*2_b32`) | 0 | **0** |
| `s_bfe_i64` | 0 | **0** |
| `buffer_wbinvl1*` | 0 | **0** |

Notes on how the two awkward gates are met:

* `lds_dword = 0` -- the `x` tile is staged **and** read as 128-bit (`ds_write_b128` / `ds_read_b128`), and the
  last-block flag is `uint64_t` so even the barrier flag is `b64`. 48 vector LDS accesses, 0 dword ones.
  `ds_bpermute_b32` (216) is excluded from the gate: it is the gfx906 lowering of `__shfl_xor`, i.e. cross-lane
  exchange, not LDS data traffic. Nothing on gfx9 can do a wave64 reduction without it.
* `buffer_wbinvl1 = 0` -- `__threadfence*()` and acquire/ACQ_REL atomics all emit `buffer_wbinvl1_vol` on gfx906
  (measured with probe kernels), so the publication path uses release-scope-**stores** + `__ATOMIC_RELAXED` agent
  loads (which lower to `global_load ... glc`, bypassing the non-coherent L1) + a relaxed `fetch_add` counter.
  The disassembly confirms `s_waitcnt vmcnt(0)` between the partial store and the counter increment, i.e. the
  release ordering that w6 got from `__threadfence()` is still enforced.

### CPU parity (`test_shortlist_parity.cpp`, `emu/hip/hip_runtime.h`)

The test `#include`s the real `.hip` and runs it through a single-threaded ucontext fibre scheduler (wave64
shuffles and block barriers behave as on hardware; blocks run serially so the cross-block reduction is real).
Every comparison is **bit-exact** against a host reference that reproduces the kernel's arithmetic (same `fmaf`
chain, same xor butterfly). All 8 cases pass:

| case | what it proves | result |
|---|---|---|
| A | shortlist == every id of a 160-token vocab, shards 54/54/52, M=1..6: published words equal the argmax over the WHOLE vocabulary | PASS, bit-exact |
| B | 45 ids from a 1,000-id universe in shuffled row order: published id is a member and equals the best member | PASS |
| C | true argmax excluded from the shortlist: kernel returns the best in-shortlist id (501, val 4.80) while the target is 9999 (val 38.40), so the draft is rejected | PASS |
| D | tie-break on the global id: {900 row0, 5 row1} -> 5; ranks {0:7, 2:3} -> 3 | PASS |
| E | Gumbel noise keyed by global id: same seed, reversed row order -> identical word | PASS |
| F | `n_rows` in {1,2,3,13}: padding waves contribute nothing | PASS |
| G | M from `DraftCtl::n_keep` (4 -> 5): slot 5 untouched | PASS |
| H | `FUSED=false`: all logits bit-identical to the reference dots | PASS |

Case A is the drop-in claim: with the shortlist set to the whole vocabulary, this kernel reproduces the
full-vocabulary answer exactly, so it can replace w6's `vj_verify_lmhead_tropical_bf16_m6` at M=1..6 without
touching the resolver.

Not covered (needs silicon): no timing model, no fp8/ue8m0 weight path (this wrapper is bf16 like w6's head
kernel), and cache/DRAM behaviour of a 55 MB-per-rank stream is unmeasured here.

---

## 4. Exact byte / ms savings for `calibrated_ds41_sim.py`

The shortlist multiplies the **byte term only** of a DSpark draft by `32768/129280 = 0.253465` (the `+0.16` /
`+0.14` terms are launch/host overhead, not bytes). The simulator has two draft lines, and they charge very
different bytes per step, so each is priced with its own constant:

```python
dsp_draft_gen2 = 5 * (0.290 / BW_NATIVE_GEN2 * 1e3 + 0.16)   # 560 GB/s
dsp_draft_pw24 = 5 * (0.120 / BW_NATIVE_PW24 * 1e3 + 0.14)   # 620 GB/s, labelled "Full Opt + 32K"
```

### Byte views of one draft step

| view | GB/step | GB/block (x5) | GB/block at 32K | saving @560 GB/s | saving @620 GB/s |
|---|--:|--:|--:|--:|--:|
| sim **gen2** constant (full vocabulary) | 0.2900 | 1.4500 | 0.3675 | **1.933 ms** | 1.746 ms |
| sim **pw24** constant (already labelled "+32K") | 0.1200 | 0.6000 | 0.1521 | 0.800 ms | 0.722 ms |
| first principles: FP8 LM-head shard only (43,094 x 5,120 B) | 0.2209 | 1.1043 | 0.2799 | 1.472 ms | 1.330 ms |
| first principles: LM head + Markov bias head | 0.2429 | 1.2146 | 0.3079 | 1.619 ms | 1.462 ms |

### Recommended simulator patch, and what each path actually gains

The honest baseline is **gen2** (0.290 GB/step = a full-vocabulary charge):

```python
dsp_draft_gen2 = 5 * (0.290 * 0.25346535 / BW_NATIVE_GEN2 * 1e3 + 0.16)     # 3.389 -> 1.456 ms
```

| path | draft block | M=6 step | tau 3.5 | tau 4.0 | tau 4.5 |
|---|--:|--:|--:|--:|--:|
| **gen2** (0.290 GB @560) | 3.389 -> **1.456 ms** (saves 1.933) | 20.21 -> 18.27 ms | 173.2 -> 191.5 (+18.3) | 198.0 -> 218.9 (+20.9) | 222.7 -> 246.3 (+23.6) |
| pw24 as written (0.120 GB @620) | 1.668 -> 0.945 ms (saves 0.722) | 16.47 -> 15.75 ms | +9.7 | +11.1 | +12.5 |

The pw24 delta is marked **double counted**: that line already carries a "+32K" label and charges only 2.42x less
than gen2, not 3.945x, so it appears to bake in a footprint reduction already. Applying this work's 3.945x on top of
it is not a real incremental gain, and it is reported above only so it cannot be quoted by accident.

### Reconciling the brief's two headline numbers exactly

The brief describes the baseline as "reading the full 129,280-vocab FP8 LM-head 5 times during DSpark's 5-token
draft" -- i.e. 0.290 GB/step -- while quoting a 1.7 ms saving that only appears at the pw24 bandwidth. Charging
0.290 GB/step at 620 GB/s, keeping the rest of the pw24 step (14.81 ms of verify/host) fixed:

| quantity | value |
|---|---|
| baseline step | 14.81 + 5 x (0.290/620 x 1e3 + 0.14) = **17.84 ms** |
| after 3.945x byte cut | 14.81 + 5 x (0.07352/620 x 1e3 + 0.14) = **16.10 ms** |
| saving | **1.746 ms/step** -- matches "-1.7 ms/step" |
| tok/s, honest baseline | tau 3.5: 196.1 -> 217.4 (+21.3); tau 4.0: 224.2 -> 248.5 (+24.3); tau 4.5: 252.2 -> 279.5 (+27.3) |
| tok/s, subtracting from the unmodified 16.47 ms step | tau 3.5: 212.5 -> 237.6 (+25.2); tau 4.0: 242.8 -> 271.6 (+28.8); tau 4.5: 273.2 -> 305.5 (+32.4) |

So **-1.7 ms/step is exact** (it is `5 x 0.290 x (1-1/3.9453)/620`), and **+25..35 tok/s is exact** for the tau
3.5..4.5 band -- but only if the pw24 step is credited with the full-vocabulary 0.290 GB draft charge that the brief
describes. If instead the pw24 line's own 0.120 GB constant is taken at face value, the incremental gain is
+9.7..+12.5 tok/s, because that baseline was already cheaper than a full-vocabulary 5-read draft could be. The
verifiable statement for this work item is the gen2 one: **-1.933 ms/step, +18.3..+23.6 tok/s at M=6**.

## 5. The risk this does not remove: acceptance

A shortlist cannot make the drafter propose a token outside it, so per-position draft agreement is capped by how
often the target's argmax is inside. Modelling `tokens/step = 1 + sum_{k=1..5} p^k` for a constant agreement `p`,
and requiring the new configuration to match the old throughput:

| path | tau0 | p0 | break-even tau | needs p >= | = fraction of p0 |
|---|--:|--:|--:|--:|--:|
| gen2 (0.290 GB) | 3.5 | 0.777 | 3.165 | 0.733 | **94.3%** |
| gen2 (0.290 GB) | 4.0 | 0.834 | 3.617 | 0.792 | **94.9%** |
| gen2 (0.290 GB) | 4.5 | 0.883 | 4.070 | 0.842 | **95.3%** |
| pw24 (0.120 GB) | 3.5 | 0.777 | 3.347 | 0.758 | 97.5% |
| pw24 (0.120 GB) | 4.0 | 0.834 | 3.825 | 0.815 | 97.7% |
| pw24 (0.120 GB) | 4.5 | 0.883 | 4.303 | 0.865 | 97.9% |

So the deployment must retain roughly **94-95%** of its current draft agreement for the gen2 byte saving to stay
net positive (97-98% on the much smaller pw24 saving). Measured coverage of the built shortlist:

* 99.70% token / 98.13% unique on the leakage-controlled 5-domain held-out split -- comfortable;
* 88.4% flat on held-out real code and markup -- below the floor;
* but 95.0-96.0% on the frequent-id core (top-50/top-100 ids) and 96.4% on ids seen 101-1000x, which is where an
  argmax actually lives, versus 70.9% on the hapax tail that carries 19% of tokens.

The honest conclusion: the 32K cut is likely net positive on chat / JSON-tool / terminal traffic, and
**marginal-to-negative on code-heavy traffic unless agreement-when-covered is high**. This cannot be settled here --
it needs the target model's real logits, which needs the GPU. If it proves marginal, section 2's size/coverage curve
shows the knobs: 49,152 (2.63x) buys 92-96% real-text coverage, 65,536 (1.97x) buys 94-97%.

## 6. Reproduce

```bash
cd /srv/dev-bulk/builds/vj-ds41-1214/w21-dspark-32k-shortlist
./build.sh all      # hipcc gfx906 compile-only, audit, CPU parity, shortlist, savings model

# individually
python3 build_dspark_shortlist.py          # + shortlist_report.json (needs numpy; `tokenizers` optional)
$HOME/venvs/hfconvert/bin/python build_dspark_shortlist.py   # adds held-out real-text coverage
python3 sim_shortlist_savings.py           # savings.json
python3 audit_hsaco.py .
g++ -std=c++17 -O2 -pthread -DVJ_HIP_EMU -Iemu -I. -I../w6-dspark-m6 -o build/parity_test test_shortlist_parity.cpp
```

`vj_dspark_shortlist_argmax.hip` includes `../w6-dspark-m6/vj_dspark_common.h` (build with
`-I../w6-dspark-m6`): the BAR0 word encoding must have exactly one definition, so it is shared with the verifier
rather than copied. `numpy` is required; the `tokenizers` package is only needed for the held-out real-text
measurement, which reports `skipped` if absent.
