# w31 — Unified `k=7` MoE + Straight-Line W4 LM Head, TP=3 Tropical Argmax

Offline only. TheRock 7.12 (`/srv/dev/opt/therock-7.12`, `--offload-arch=gfx906`) **compile-only** plus CPU parity
through the *same header the kernels compile*. No GPU was executed: `/dev/kfd`, `gpuq`, `rocm-smi` were never
touched, and nothing outside this directory was written. `w24` and `model.py` were read only.

Reproduce everything: `./run_all.sh` (1 compile → 2 gate audit → 3 MoE parity → 4 LM-head parity).

---

## 0. Read this first

| Claim | Status |
|---|---|
| Two `.hip` sources + TheRock 7.12 gfx906 `.hsaco` objects under `hsaco/` | **Yes** — `vj_moe_dot8_swl10_k7.hsaco` (28,816 B, 3 kernels), `vj_ds41_lmhead_w4_tropical.hsaco` (10,104 B, 2 kernels) |
| Every kernel passes the hard gate (VGPR ≤ 64, 0 spills, 0 B scratch, `lds_dword` = 0, `s_bfe_i64` = 0, `.text` ≤ 24,576) | **Yes, 5/5** — worst VGPR 47, worst `.text` 6,752 B |
| Unified `k=7` MoE matches separate `routed(top-6) + shared_expert` to ≤ 1e-6 relL2 | **Yes** — measured **6.1e-08** |
| Straight-line W4 LM head + TP=3 Tropical Argmax bit-exact on full vocab **and** the 32K shortlist, including cross-shard ties | **Yes** — 100% same global token id, all cases |
| `swiglu_limit` on the shared expert resolved from `model.py` (not assumed) | **Yes** — line **889** passes `args.swiglu_limit` into the shared `Expert`, so it is **10.0**, same as routed |
| BAR0 rule 1 (`s_waitcnt vmcnt(0); __threadfence_system();` on the flag publisher only) | **Yes, verified in the emitted ISA** (1 fence per publishing kernel, drain immediately before) |
| Runtime A/B toggles implemented | **Yes** — `VJ_DS41_UNIFIED_K7`, `VJ_DS41_STRAIGHT_LMHEAD` in `vj_ds41_k7_abi.hpp`, default OFF |
| Any of this executed on silicon | **No.** No numeric check has ever run on a GPU for these kernels; the CPU parity is the only numeric evidence. |

---

## 1. Files

| file | role |
|---|---|
| `vj_ds41_k7_common.hpp` | **host+device** math: the three code decoders, `sdot4`, `dot32_blk`, `swiglu` (clamped), the tropical word, the lane bodies (`gu_lane`, `down_lane`, `head_lane`), the butterfly reductions. The kernels and both CPU tests instantiate *this* source. |
| `vj_moe_dot8_swl10_k7.hip` | unified `k=7` MoE: `vj_moe_k7_gu_q2_kernel`, `vj_moe_k7_gu_q3_kernel`, `vj_moe_k7_down_kernel` |
| `vj_ds41_lmhead_w4_tropical.hip` | straight-line W4 head + fused TP=3 tropical argmax: `vj_lmhead_w4_prep_xq_kernel`, `vj_lmhead_w4_tropical_kernel` |
| `vj_ds41_k7_abi.hpp` | host side: launch geometry, shard arithmetic, env toggles |
| `test_moe_k7_parity.cpp`, `test_lmhead_parity.cpp` | CPU parity (g++, no emulator) |
| `extract_hsaco.py`, `audit_hsaco.py` | bundle extraction + gate audit (`build/AUDIT.md`, `build/audit.json`) |
| `hsaco/`, `build/` | compiled objects, remarks, audit, parity logs |

---

## 2. Why `k=7` is legal: the shared expert is the same shape as a routed one

`model.py:889`:

```python
assert args.n_shared_experts == 1
self.shared_experts = Expert(args.dim, args.moe_inter_dim, swiglu_limit=args.swiglu_limit)
```

So the shared expert has **`moe_intermediate_size` = 2304** — identical to each routed expert — and the **same
`swiglu_limit` (10.0)**. Two consequences the brief asked to settle:

1. **`swiglu_limit` on slot 7 is 10.0, not "unlimited".** Gate 5 of the MoE parity test drives all five clamp cases
   and additionally proves the gate clamp is *one-sided*: clamping a negative gate would change the value, and it
   does not (`model.py:848` clamps `up` on both sides, `849` clamps `gate` only from above).
2. **2304 / 3 = 768 exactly**, so with the project's Recipe-B intermediate sharding each GPU's shared slice is the
   same 24×32-wide block shape as a routed slice. Slot 7 therefore needs no special geometry — only a different
   weight format (W4) and `weight = 1.0` (`model.py:905`: `y += self.shared_experts(x)`, no weights argument).

Because the shared expert is sharded over the intermediate dim like a routed one, its three per-rank partials ride
**the same all-reduce** as the routed partial instead of a second one. That is the whole fusion: one output
accumulation, one AR, one activation quantization.

**Slot order (Ledger D6).** Slots 0…5 stay in ascending order and slot 6 is appended **last**, so the routed partial
sum is bit-identical to the separate routed pass up to the point where the shared term enters. The only float deltas
versus "routed AR, then + shared AR" are (a) the shared term lands in the same chain instead of a second one and
(b) one AR instead of two. Both are measured, not argued — §5.

---

## 3. The two kernels

### 3.1 Unified `k=7` MoE — `vj_moe_dot8_swl10_k7.hip`

| launch | grid | block | mapping |
|---|---|---|---|
| `vj_moe_k7_gu_{q2,q3}_kernel` | `(7*6, M)` = `(42, M)` | 256 | 4 waves × **one wave = one 32-intermediate block** (32 rows × 2 lanes) |
| `vj_moe_k7_down_kernel` | `(160, M)` | 256 | 4 waves × 8 sub-waves × 8 lanes = **32 output rows** per WG |

Formats: routed gate+up is **Q2 or Q3** (two instantiations; the slot-6 branch to W4 is *wave-uniform*, taken from
`blockIdx.x`, so it costs no divergence). Every down plane is **W4** for routed **and** shared, so the down kernel has
no format branch at all.

**The `K = 768` sub-wave packing (w12 item #8).** A down row is `K = 768` per rank = 24 blocks of 32 weights, and
24 / 8 = 3 exactly, so a row gets **8 lanes** and 3 blocks each: 100 % lane utilisation, 8 rows per wave64, 32 rows
per WG. The gate+up path is also exact: `D = 5120` → 160 blocks, 2 lanes × 80 blocks. Both are unit-stride
interleaved so a sub-wave's loads stay inside one 128 B line.

Three things that had to change to meet the hard gate, each with the reason:

* **No scalar LDS anywhere.** The usual `sm_y[32]` staging buffer for the 32-value amax/quantize step lowers to
  `ds_write_b32` / `ds_read_b32`, which the `lds_dword = 0` gate forbids (first draft measured 3 and 18 such ops).
  The gate+up kernel now maps **one wave to exactly one 32-intermediate block**, so that reduction is a wave-wide
  `__shfl_xor` instead of an LDS round-trip. The down kernel stages **only** its 7×768 int8 vectors, as `uint4`
  (`ds_*_b128`, not gated), and reads ids/scales from global (168 floats, L1-resident). The FP16 prepush payload is
  gathered with shuffles into lane 0 of each wave, which then issues **one 16 B store for its 8 rows**.
* **`VJ_Q3_DOT8` is bit-sliced** (8 B magnitude plane + 4 B sign plane per 32 weights = 12 B) for the same reason
  w24's `vj_q3_gu_row_iq2s` is: a 3-bit code is not 16 B addressable.
* **Packed sign extension is a carry trap, not a borrow trick.** `((ws & 0x0F..) ^ 0x08..) - 0x08..` is wrong on a
  packed word: a byte that must go negative borrows *through* the zeroed spacer byte and drops the byte after it by
  one (measured: code 10 decoded as −7 instead of −6). The decoders XOR-bias then **ADD**-bias (`x + 0xF8`) in two
  passes over the byte halves {0,2} and {1,3}; an add can only carry, and every carry lands in a spacer byte the
  final mask discards. This is documented in `vj_ds41_k7_common.hpp` so it is not reintroduced.

### 3.2 Straight-line W4 LM head + TP=3 Tropical Argmax — `vj_ds41_lmhead_w4_tropical.hip`

| launch | grid | block | mapping |
|---|---|---|---|
| `vj_lmhead_w4_prep_xq_kernel` | `(20, M)` | 256 | rms-normed fp32 → int8 + one FP16 scale per 32 |
| `vj_lmhead_w4_tropical_kernel` | `(ceil(rows/16), M)` | 256 | 16 sub-waves × 16 lanes, one vocab row each; 160/16 = 10 blocks per lane |

This replaces Ling's bytecode head + separate argmax + separate all-reduce (Ledger F3/F4) with **two launches** that
produce an 8 B/token answer. Nothing but the 8 B word crosses PCIe:

```
hi32 = order-preserving float key      lo32 = ~GLOBAL token id
```

so the numeric max over the 3 shard words is `(max value, lowest global id)`. Packing the **global** id is
mandatory because the shards are asymmetric (`43,094 / 43,093 / 43,093`, and `10,923 / 10,923 / 10,922` for the
shortlist): a local row index would silently change which token wins a tie on a different rank.

**BAR0 fence (Ledger rule 1, failure F2).** Payload words are COH-WC, the per-peer flag is UC. Without a fence the
flag becomes visible before the payload drains, the peer reduces a stale word from the previous epoch, and the run is
non-deterministic and eventually hangs the GPU — the Pass-Ling-4g failure that cost a BACO reset. Both publishing
kernels therefore do:

```cpp
__builtin_nontemporal_store(word, &mail[q][...]);        // payload first
asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
__threadfence_system();                                  // publishing thread ONLY (tid == 0)
__builtin_nontemporal_store(flag_val, flag[q]);          // then the flag
```

and the audit *checks the ISA* rather than trusting the source: exactly 1 `buffer_wbinvl1_vol` in each publishing
kernel, 0 in the three that publish nothing, and every instance immediately preceded by `s_waitcnt vmcnt(0)`. A
whole-wave fence is deliberately not used — that is what cost Ling 0.8 tok/s (Ledger §4.1).

---

## 4. Launch reduction and bytes per token

### 4.1 Launches

Baseline per layer for DS41's MoE block, with the shared expert on its own path (5 launches, 2 ARs):

| # | baseline launch | unified replacement |
|---|---|---|
| 1 | routed gate+up | `vj_moe_k7_gu_*` (slots 0…5 **and** 6) |
| 2 | routed ActMul + quantize (separate op — Ling's X-ray shows it as its own 768-element launch) | folded into the gate+up wave shuffle |
| 3 | routed down | `vj_moe_k7_down_kernel` (one accumulation, slots 0…6) |
| 4 | shared gate+up | folded into (1) |
| 5 | shared down | folded into (3) |
| — | 2× BAR0 AR (routed, shared) | **1** AR per layer |

**5 → 2 per layer ⇒ 40 layers × 3 = `-120` launches/token, `-40` ARs/token.** (If the deployed baseline fuses its
ActMul instead, the honest delta is `-80` launches/token and `-40` ARs — the AR reduction is unconditional.)

### 4.2 Bytes/token at M=1, per rank

All 7 experts are **computed per GPU** (intermediate-sharded, Recipe B), which is the geometry that makes `k=7` a
single pass. That is the design's real cost and it dominates everything:

| stage | per layer | per token (40 layers) |
|---|--:|--:|
| routed gate+up, 6 experts, Q3 (3 b/w) | 20.64 MB | 825.7 MB |
| shared gate+up, W4 | 4.42 MB | 176.9 MB |
| down, 7 experts, W4 (incl. exact FP32 `gdb`) | 17.20 MB | 688.1 MB |
| **total** | **42.27 MB** | **1.69 GB/rank (5.07 GB across TP=3)** |

With 2-bit routed gate+up this drops to 1.45 GB/rank. At ~430 GB/s per MI50 that is ~3.9 ms/token of pure weight
streaming — the MoE block, not the head, is the decode bottleneck. *(Not measured: no GPU. This is arithmetic from
the plane sizes.)*

LM head, per token per GPU:

| mode | rows/GPU | weight plane | scales | total |
|---|--:|--:|--:|--:|
| full vocab | 43,094 | **110.32 MB** | 13.79 MB | **124.11 MB** |
| w21 32K shortlist | 10,923 | **27.96 MB** | 3.50 MB | **31.46 MB** |

The brief's `110 MB` / `28 MB` are the weight planes; the delta is the FP16 scale plane (2 B per 32 weights), stated
here rather than folded away. Cross-GPU cost collapses from 505.0 KB of fp32 logits to **8 B/token** (64,640×).

---

## 5. Gate audit — 100 % PASS (TheRock 7.12, gfx906)

From `build/audit.json` / `build/AUDIT.md` (`amdclang++ --cuda-device-only -c`, resource remarks + pure-Python ELF
read + `llvm-objdump -d --mcpu=gfx906`):

| kernel | VGPR | SGPR | scratch | spills v/s | waves/SIMD | `.text` B | gate |
|---|--:|--:|--:|--:|--:|--:|---|
| `vj_moe_k7_gu_q2_kernel` | 45 | 39 | 0 | 0/0 | 5 | 5,528 | PASS |
| `vj_moe_k7_gu_q3_kernel` | 44 | 49 | 0 | 0/0 | 5 | 6,752 | PASS |
| `vj_moe_k7_down_kernel` | 47 | 46 | 0 | 0/0 | 5 | 6,680 | PASS |
| `vj_lmhead_w4_prep_xq_kernel` | 11 | 22 | 0 | 0/0 | 10 | 940 | PASS |
| `vj_lmhead_w4_tropical_kernel` | 31 | 27 | 0 | 0/0 | 8 | 3,024 | PASS |

| kernel | `v_dot4_i32_i8` | `lds_dword` | `ds_bpermute` | `ds_*_b128` | `s_bfe_i64` | `scratch_*` | `buffer_wbinvl1` | fence |
|---|--:|--:|--:|--:|--:|--:|--:|---|
| `vj_moe_k7_gu_q2_kernel` | 32 | **0** | 8 | 5 | **0** | **0** | 0 | n/a (no BAR0) |
| `vj_moe_k7_gu_q3_kernel` | 32 | **0** | 8 | 5 | **0** | **0** | 0 | n/a |
| `vj_moe_k7_down_kernel` | 56 | **0** | 11 | 15 | **0** | **0** | 1 | `s_waitcnt vmcnt(0)` before |
| `vj_lmhead_w4_prep_xq_kernel` | 0 | **0** | 5 | 0 | **0** | **0** | 0 | n/a |
| `vj_lmhead_w4_tropical_kernel` | 8 | **0** | 16 | 13 | **0** | **0** | 1 | `s_waitcnt vmcnt(0)` before |

Object `.text` totals: 19,224 B (MoE, per-kernel max 6,752) and 4,048 B (head, per-kernel max 3,024) — the gate is
per kernel at 24,576 B, and both objects also fit it whole.
`ds_bpermute_b32` is the `__shfl_xor` lowering (cross-lane exchange), not LDS data, and is not gated.

---

## 6. CPU parity results

Both harnesses compile `vj_ds41_k7_common.hpp` with g++ and drive the **kernel's own** lane bodies — a
re-implementation would prove nothing (Ledger rule 2).

### 6.1 Unified `k=7` MoE — `build/parity_moe.log`

`D=5120, local_ff=768, inter=2304, slots=7, ranks=3, M=2`, six distinct routed experts on a real 3-rank split.

| gate | comparison | result |
|---|---|---|
| 1 | **unified k=7 vs separate routed(top-6) + shared** | **relL2 = 6.108e-08** ≤ 1e-6 |
| 2 | separate reference vs rounding-free (double) reference | 8.854e-08 |
| 3 | unified k=7 vs rounding-free reference | 8.631e-08 |
| 4 | 3-way 768/rank split vs **full-width 2304 on one rank** | 9.496e-08 |
| 5 | `swiglu_limit` = 10: 5 clamp cases + one-sidedness of the gate clamp | bit-equal to `model.py` |
| 6 | `dot32_blk` integer dot vs a scalar decode, Q2 / Q3 / W4 | bit-exact, all three |

Gate 4 is the structural premise: it slices a real 2304-wide shared expert into 768/rank and checks the split
against the whole, so "768/rank is exact" is a measurement rather than an assumption.

### 6.2 Straight-line W4 head + TP=3 Tropical Argmax — `build/parity_lmhead.log`

| gate | check | result |
|---|---|---|
| 1 | tropical word algebra, exhaustive over a value×id grid | max value, **lowest global id**; −0.0 ≡ +0.0; NaN cannot win |
| 2 | full vocab **43,094 / 43,093 / 43,093**, kernel path vs sequential-order reference | **100 % same global id** (per-rank argmax 4,387 / 73,951 / 104,781) |
| 3 | 32K shortlist **10,923 / 10,923 / 10,922** with w21's **real** `dspark_shortlist_32k.bin` tables | **100 % same global id** (tokens: 129,273 and 1,548) |
| 4 | cross-shard tie: rank 0's last row (gid 43,093) vs rank 1's first row (gid 43,094) | both rows verified to tie exactly, winner **43,093** |
| 5 | intra-shard tie (rows 17 vs 40) and the shortlist's 797-run tail shard | lowest global id wins; tail row maps to the highest id (129,279) |
| 6 | rowmap integrity | 32,768 distinct global ids, all < 129,280 |

---

## 7. Ledger compliance

| rule | how this work satisfies it |
|---|---|
| **1. BAR0 fence on the flag publisher only** | §3.2; verified in the ISA by `audit_hsaco.py` (count per kernel + drain-before-fence), not by inspection of the source. |
| **2. Never assume CPU tests prove kernel wiring** | The harnesses run the kernel's own bodies, but nothing here claims a plan is wired. `vj_ds41_k7_abi.hpp` exposes launch geometry and the toggles so the engine work is a separate, checkable step. |
| **3. ≤ 2,048-packet AQL ring** | The unified pass *reduces* launches by 120/token; nothing here adds per-token dispatches. |
| **4. Isolate one kernel at a time with A/B toggles** | `VJ_DS41_UNIFIED_K7` and `VJ_DS41_STRAIGHT_LMHEAD`, default **0**, independent of each other. |
| **5. Preserve exact reduction trees (D6)** | Routed slots stay ascending 0…5 and the shared term is appended last; gate 1 shows the resulting delta is 6.1e-08, i.e. structure-preserving, not a re-associated sum. |
| **D4 (IQ2 VALU cost)** | Q2 keeps a shift/mask decode (2.5 VALU/weight); that is the documented gfx906 2-bit cost, not a defect here. Q3 avoids it with the bit-sliced planes. |
| **F2 / §4.1 (fence cost)** | Fence is on `tid == 0` only; never whole-wave. |
| **§4.2 / §4.3 (single-writer buffers)** | Every per-block partial and flag write is `tid == 0`; LDS staging is per-WG. |

---

## 8. Open items — what this does **not** establish

1. **No silicon.** No kernel here has executed. Gate margins are static and parity is CPU-only; a first live run must
   still go through `VJ_VM_OP_PROFILE=1` X-Ray on one kernel at a time (Ledger rule 4).
2. **The `5 → 2` baseline is the project's op plan, not something I ran.** The `-40` AR/token reduction is
   unconditional; the launch delta follows the baseline column in §4.1 exactly.
3. **`k=7` computes all 7 experts on every GPU.** That is what the 768/rank geometry implies and it is what the
   1.69 GB/rank/token figure reflects. An expert-parallel alternative (≈2 local experts/rank) would cut the weight
   stream ~3× but cannot be a single unified pass.
4. **The W4/Q3/Q2 packers are not written here.** `vj_ds41_k7_common.hpp` documents the exact byte layout each
   decoder expects; the packer must match it, and gate 6's scalar decode is the spec in executable form.
5. **Scale-plane bytes are real.** 124.11 MB/GPU for the full-vocab head, not 110.32 MB; the difference is the FP16
   per-32-block scale plane. A u8/e8m0 scale plane would recover 10.3 MB if that ever matters.
