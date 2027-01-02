# w29 — DS41 Ledger-Trap Audit and Launch-Fusion Architecture

**Subject:** DeepSeek-V4.1-Flash-1214 (`ds41`, 40 backbone + 3 DSpark layers) on 3× AMD Instinct MI50 (`gfx906`, TP=3)
**Audited trees (read-only):** `w24-wire-ds41-gpu-ops/src`, `w28-ds41-bringup-ready/src`
**Reference (read-only):** `$MNT/e/models-test/deepseek-v4.1-flash-1214/inference/{model.py,config.json}`
**Ground rule set:** `genesis-exp/OPTIMIZATION-LEDGER-2026-12-14.md` (Ling-3.2-Air + HY4-Flash live-silicon lessons), Rules #1–#5.
**Isolation:** zero GPU execution, no `/dev/kfd`, no `gpuq`, no `rocm-smi`, no `vj_hsaco_gate` run. Read-only on `w24/src`, `w28/src`, `$EXP/src`. Every output written under this directory. The only executable introspection was `llvm-objdump -d` on pre-existing `.hsaco` objects (to confirm what `__threadfence_system()` and `__atomic_thread_fence(RELEASE)` actually emit on gfx906).

---

## 0. Executive verdict

| Question | Answer |
|---|---|
| Is DS41 clear of the 6 ledger traps? | **No. 1 PASS, 1 PASS-with-guard, 4 FAIL** (traps 2, 4, 5, 6). |
| Worst trap | **Trap 5** — the entire DSpark draft head (`main_proj`, `main_norm`, `markov_head`, `confidence_head`) is *named in the checkpoint map but never lowered into the plan*. `accepted = 0` is guaranteed; this is a byte-for-byte repeat of Ling **F1** (`accepted = 0/47`). |
| Second worst | **Trap 4a** — the mHC `pre` coefficient is wired to the wrong producer. `model.py` is a **one-step pipeline** (`pre_mix` arrives from the *previous* block's FFN); `vm_lower_ds41.cpp` binds the *same block's* mix, and the head collapse drops the coefficient entirely. Deterministic garbage, i.e. Ling **F2/F3**. |
| Third | **Trap 2** — correct at `M=1`, but `RankState::pos_patches` is applied in exactly one function. Every other token path (`prefill_chunk`, `verify_batch`, `step_decode_batch`, `mtp_run`) ships a **stale position** into the KV-ring write and the candidate length. |
| Launch cost | **748 backbone + 1 head + 54 MTP = 803 launches/token**, and 803 launches = **804 AQL packets** (1 packet per Launch, `grid_z`/`grid_y` inside one packet). At Ling's measured 10–14.5 µs/launch this is **8.0–11.6 ms of pure launch gap** against an **8.38 ms** HBM2 floor — the plan is launch-bound, not bandwidth-bound. |
| Reaching ≤ 180 launches | Achievable, but **the three requested fusions only get to 459**. A 4-launch-per-layer split lands at **≈ 180**; a 2-launch-per-layer half-block layout reaches **89** but needs the `.text ≤ 24,576 B` per-kernel gate renegotiated (`vj_universal_vm`'s mla block is already at 24,120 B). |

---

## PART 1 — Hard trap audit, PASS/FAIL

### Summary table

| # | Trap (ledger ref) | Verdict | One-line proof |
|---|---|---|---|
| 1 | BAR0 `__threadfence_system()` (F2 / Rule #1) | **PASS** (2 latent FAILs off the DS41 path) | `vj_vm_ar.hpp:148-151` defines the canonical `ar_fence_system()`; every DS41-reachable peer-flag site uses it. `vj_ds41_hc.hip` / `vj_ds41_cand.hip` do **no** BAR0 work at all. |
| 2 | Per-token kernarg patching (F2 / Rule #2) | **FAIL** | `pos_patches` is applied **only** at `vm_engine.cpp:7367-7372` inside `VmEngine::step()`. `prefill_chunk` (`:9003`), `verify_batch` (`:8240`), `step_decode_batch` (`:8517`), `mtp_run` (`:10038`) never touch it. |
| 3 | 2,048-packet AQL ring (D2 / Rule #3) | **PASS today, unguarded** | 804 packets/token ≤ the 2,048 `kernarg_slot` cap (`kfd_runtime.cpp:2481-2486`). No plan-level assert exists; a per-row/per-expert dispatch form overflows at `M≥3`. |
| 4 | Per-layer norm & redundant WG writes (F2/F3) | **FAIL** (a) and (c); (b) PASS | (a) norm *selection* is right, but the mHC `pre` pipeline skew is wrong (`vm_lower_ds41.cpp:345`, `:453`, `:508`). (c) `hc_norm` HcFlat re-reduces the whole stream in **every** WG (`vj_universal_vm.hip:765-772`). |
| 5 | DSpark `mtp.0/1/2` parity (F1) | **FAIL — hard blocker** | `mtp_main_proj.weight`, `mtp_main_norm.weight`, `mtp_markov_head.weight`, `mtp_markov_embed.weight`, `mtp_confidence.weight` appear **only** in `w28/core/vm_lower_ds41_report.cpp:100,259` (byte accounting) — never in a `Launch`. |
| 6 | A/B isolation toggles (Rule #4) | **FAIL** | **Zero `VJ_DS41_*` runtime toggles** exist. `VJ_VM_OP_PROFILE` X-Ray is present (`vm_engine.cpp:566`) and does cover standalone dispatches (`:3798-3800`). |

---

### Trap 1 — BAR0 `__threadfence_system()` — **PASS**

`ops/kernels/vj_vm_ar.hpp:148-151` is the canonical helper and it is correctly formed:

```cpp
VJ_AR_HD void ar_fence_system() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __threadfence_system();
}
```

Every peer-flag site reachable from a DS41 launch:

| site | fence before flag | fence after wait |
|---|---|---|
| `vj_vm_ar.hpp:238` peer_flag (tile AR) | `ar_fence_system()` @`:235` | `ar_fence_system()` @`:270` |
| `vj_universal_vm.hip:1334` peer_flag (TP3 ReduceArgmax) | `__threadfence_system()` @`:1332` | `__threadfence_system()` @`:1347` |
| `vj_vm_straight_head.hiph:171` peer_flag (straight head) | `ar_fence_system()` @`:169` | `buffer_wbinvl1` @`:190` + `ar_fence_system()` @`:191` |
| `vj_vm_straight.hip:657` peer_flag (GEMV epilogue) | `s_waitcnt vmcnt(0)`+`__threadfence_system()` @`:644-645` | `buffer_wbinvl1` @`:781` |
| `vj_vm_verify_straight.hip:1085,1086,1092` | present | present |

`__threadfence_system()` on gfx906 already lowers to `s_waitcnt vmcnt(0)` + `buffer_wbinvl1_vol` — verified by disassembly of the shipped objects (`vegajet_megakernel_vm.hsaco` @ `0x2638/0x263C`, `vj_vm_ar.hpp`'s inline copy @ `0x2E88/0x2E8C`). So the explicit `asm` in `ar_fence_system()` is belt-and-braces, not load-bearing.

**DS41-specific answer:** `vj_ds41_hc.hip` (65 lines, 4 kernels) and `vj_ds41_cand.hip` (116 lines, 2 kernels) contain **no** `peer`, `epoch`, `ArTile`, `BarGlc`, `p2p`, `grid_barrier` or `threadfence` token. `vj_ds41_cand.hip:58` has one `atomicAdd(&hist[...])` — a device-local histogram. **The trap does not apply to either file.**

**Two latent FAILs, both off the DS41 execution path:**

1. `vegajet_megakernel_vm.hip:264-271` — the fence is inside `if (tid == 0u)` while waves 1–3 issued the COH-WC payload stores at `:260-261`. This is the exact F2 shape. It survives only because LLVM hoisted the `s_waitcnt` out of the predicate (verified at `0x2610`, before `s_barrier` @ `0x2614`). **Fix:** move `s_waitcnt vmcnt(0); __threadfence_system();` above `if (tid == 0u)` and bound the spin at `:267` with the `ar_clock()`/`kTimeoutTicks` + `ar_spin_abort` pattern from `vj_vm_straight_head.hiph:173-185` (banned pattern D10).
2. `vj_vm_bar0_ar_batch.hip:183` — `__atomic_thread_fence(__ATOMIC_RELEASE)` with the comment "system scope", which is false: `release` lowers to `s_waitcnt vmcnt(0) lgkmcnt(0)` only. The object contains **0** `buffer_wbinvl1_vol`. **Fix:** replace `:183` with `ar::ar_fence_system()`. `VJ_BAR0_AR_BATCH` is off by default (`vm_engine.cpp:87`) and the kernel has never run on silicon — latent, not live.

---

### Trap 2 — Per-token kernarg patching — **FAIL**

**Mechanism (correct at M=1).** `vm_engine.cpp:3787-3794` packs each standalone dispatch:

```cpp
s.standalone_args->push_back(dsp.args);
for (const auto& lp : last_patches)
    s.pos_patches.push_back({s.standalone_args->size() - 1, lp[0], lp[1], lp[2]});
...
tl.direct_kernarg = s.standalone_args->back().data();
tl.direct_bytes   = dsp.kernarg_bytes;
```

`last_patches` is filled by two packers only: `pack_ring_write` → `{pos_off, kind 0, div 1}` (`:3619`) and `pack_cand_select` → `{len_off, kind 1, div=ratio}` (`:3629`). `RankState::pos_patches` is declared at `vm_engine.hpp:446`.

**Is `tl.direct_kernarg` able to overwrite `pos_patches`?** Not as an aliasing hazard — the two are *deliberately* the same buffer. `direct_kernarg` points into `standalone_args[arg]`, and the patch writes `ptr + offset` inside that same kernarg struct (`:7369-7370`). The AQL enqueue reads `direct_kernarg` **per token** (`:11915-11920`), not from a cached template, so the patched bytes reach the device. Correct.

The three real defects:

**(i) `pos_patches` has exactly one application site, and it is not on the prefill/verify/MTP paths.**

```cpp
// vm_engine.cpp:7367-7372 — the ONLY application in the tree
for (auto& rs : r.st)
    for (const auto& pp : rs.pos_patches) {
        const uint32_t v = pp.kind == 0 ? pos : (pos + 1) / std::max(pp.div, 1u);
        std::memcpy((*rs.standalone_args)[pp.arg].data() + pp.offset, &v, sizeof v);
    }
```

`grep -rn pos_patches` over the whole tree returns **three** lines: the declaration, the push, this loop. `prefill_chunk` (`:9003`), `verify_batch` (`:8240`), `step_decode_batch` (`:8517`) and `mtp_run` (`:10038`) all dispatch the same `Ds41KvRing` / `Ds41Cand` launches and never re-patch. So on a prompt prefill, **every** ring write lands on `pos = 0` (the value left by the last `step()`) and `cand_select.len` is stale. The 128-slot window ring is overwritten at one slot for the whole prompt.

**Exact fix:** hoist the loop into a helper and call it from every entry point:

```cpp
// vm_engine.hpp, next to RankState:
void patch_positions(Replica& r, uint32_t pos);   // vm_engine.cpp
// body = the current :7367-7372 loop
```
then `step()` → `patch_positions(r, pos)`; `prefill_chunk(r, toks, pos0, M, …)` → `patch_positions(r, pos0 + m)` **inside the per-row loop** (each row's ring slot differs); `verify_batch` → same, per `m`; `mtp_run` → `patch_positions(r, pos0 + m)`.

**(ii) `StepUploads::word()` does not drop updates on `!capacity` — the Ling 4d bug is structurally absent — but only because the caller is gated.**

```cpp
// vm_engine.cpp:6966-6972
bool word(uint32_t rank, uint64_t dst, uint32_t value, std::string* why) {
    if (closed) return refuse_closed(why);
    auto& s = slices[rank];
    if (!fits(s, 0, 0, 1) && !flush(why)) return false;   // flush() -> publish(false) -> `if (!capacity) return true;`
    s.word(dst, value);
    ++calls;
    return true;
}
```

`publish()` returns `true` immediately at `:6925` when `!capacity`, so `word()` would *record* a patch into `slices[rank]` that `publish()` then never uploads and never resets — i.e. the Ling-4d silent drop is still present in `word()` itself. It is unreachable because **both call sites are gated on `sparse()`** (`:7441`, `:7556`), with a synchronous `uploads.upload()` fallback in the `else` (`:7487-7497`, `:7563`). **Verdict:** the invariant is correct by caller discipline, not by construction. **Fix (defensive):** add `if (!capacity) return backend.upload_u32(rank, dst, value, why);` as the first line of `word()` so the function is safe standalone.

**(iii) `s.word()`'s return value is discarded (`:6970`), so a `patch_cap_` overflow silently loses a position word.** `fits()` is checked *before* the flush but not re-checked after. `stage_patches = patches + 32` (`:7402`) gives headroom today, but the failure mode is silent. **Fix:** `if (!s.word(dst, value)) return flush(why) && backend.upload_u32(...)`.

---

### Trap 3 — 2,048-packet AQL ring — **PASS today, no guard**

**One `Launch` = exactly one AQL packet.** Chain of evidence:

- `range` gets one entry per plan launch (`vm_engine.cpp:2091-2092`); one `TokenLaunch` is pushed per plan index (`:3796` standalone, `:3898` bytecode), asserted `s.launches.size() == gpu_range.size()` (`:3921-3922`).
- `enqueue_kernel` writes **one** `AqlDispatchPacket` per call (`kfd_runtime.cpp:2540-2561`); `enqueue_launches` calls it once per launch (`:11916` standalone, `:11939-11941` bytecode).
- Multiple `__global__` symbols per object do **not** multiply packets: one symbol is resolved per launch (`vm_engine.cpp:3769-3775`). `vj_ds41_hc.hsaco` holds 4 kernels and is hit by 344 *separate* launches.
- Multiple ops inside a launch do not add packets: the in-kernel cooperative barrier is `grid_barrier` (`vj_universal_vm.hip:1363`) driven by the `num_ops` loop at `:1424-1427`.
- `grid_y`/`grid_z` are fields of the single packet (`kfd_runtime.cpp:2551`).

**Launch count, reproduced from code and confirmed against `w24/reports/dry_full43.txt:5-47`:**

```
40 × 18                                     = 720
+ 2 × |{2,8,14,20,24,28,32,36}|       = 8   = +16   (side: pre-index + index halves)
+ 2 × |{20,24,28,32,36}|              = 5   = +10   (two-level candidate)
+ 1 × |{1,14}|                        = 2   =  +2   (engram)
                                              ----
backbone (40 layers)                        = 748   ← matches w24/REPORT.md:22 exactly
MTP (3 × 18)                                =  54
head (:507)                                 =   1
                                              ----
whole model                                 = 803
```

Per-layer classes: 18 base · 19 engram · 20 kv-source · 21 kv-source+engram · 22 kv+index or index-only. (w24's REPORT.md:22 parenthetical "(18-20 per layer)" is wrong — the code emits 18–22. Its `:113` "748/token" silently drops the 54 MTP + 1 head launches.)

**The binding limit is not the ring, it is the kernarg slot table:**

```cpp
// kfd_runtime.cpp:2481-2486
if (q.kernarg_slot >= 2048u) {
    std::fprintf(stderr, "[vegajet::kfd] rank %zu exhausted %u kernarg slots: …");
    return false;   // never wait for a peer whose dispatch has not yet been enqueued
}
```

with the only recycle point at `:2637-2639`, inside `wait_idle`:

```cpp
if (q.kernarg_fence_end != 0 && q.kernarg_fence_end == q.next_write_idx &&
    __atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE) == 0)
    q.kernarg_slot = 0;
```

`q.ring_packets = 2048u` (`kfd_runtime.cpp:1330` in w24, `:1331` in w28) is only flow control: `aql_wait_space(q, 2u, 5000000ULL)` (`:410-430`), called at `:2538` (kernel) and `:2580` (barrier), *blocks and publishes early* rather than overflowing. A "chunk" = the enqueues between two `wait_idle` calls = **one token submission**.

**Arithmetic:**

| configuration | enqueues per chunk | vs the 2,048 slot cap |
|---|---|---|
| M=1 full model | 803 launches + 1 `kfd_step_inputs` + 1 `BARRIER_AND` = **804** | 804 ≤ 2048 — **fits, 39 % used** |
| M=6, one chunk (no architecture for it) | 804 × 6 = **4,824** | **fails at enqueue 2,049 — 2.35× over** |
| M=6, 6 serial `step()` (what the code actually does) | 804 per submit, 6 submits | fits — each chunk recycles the slots |
| a hypothetical per-row/per-expert dispatch form at M=6 | 803 + 40 × 6 × 6 = **2,243** | **fails at 2,049** — this is the D2 shape |

**Does `w24`'s 748 overflow at `M=6`?** Not in the architecture as written — because **DS41 cannot run `M=6` at all**:

```cpp
// vm_engine.cpp:4098-4104
bool elig = !paired_ar && be_->supports_batch_dispatch() && s.batch_k.ready() && s.values && s.values_bytes
            && !eng_.on && body_end > 0 && !has_standalone(plan_);
```
`has_standalone(plan_)` is true for DS41 (router/hc/wo_a/ring/cand are all standalone), so `batch_eligible = false` (`:4174` is unreachable), so `step_batch`'s `use_batch_verify` (`:8076`) is false and it falls to the serial loop at `:8136-8146` — **6 independent `step()` calls**. `VmEngine::create` says so out loud at `:597-605`: *"… M=1 token path only (serial prefill and verify, no straight-line rewrite, no r0.mtp draft)"*.

**Verdict:** PASS today, but the invariant *"launch count is independent of M"* is an accident of the layer-static plan and is asserted nowhere. **Exact fix:** add a plan-level refusal in `VmEngine::create`, next to the `has_standalone` warning:

```cpp
constexpr size_t kAqlKernargSlots = 2048;
if (e->plan_.launches.size() + 2 > kAqlKernargSlots)
    return fail("the token plan emits " + std::to_string(e->plan_.launches.size()) +
                " launches; the AQL kernarg slot table holds " + std::to_string(kAqlKernargSlots) +
                " per submission (kfd_runtime.cpp kernarg_slot)");
```
DS41 at 803 is 39 % of the cap — fine now, and the assert is what stops the next fusion pass from silently reintroducing D2.

---

### Trap 4 — Per-layer norm & redundant WG writes — **FAIL (a), PASS (b), FAIL (c)**

#### 4(a) Norm binding — **selection PASS, mHC `pre` pipeline FAIL**

Layer-0-dense-vs-MoE (the Ling Pass-4f / `vm_engine.cpp:3714` bug class) **does not exist in DS41**: all 40 backbone layers are MoE (`dry_full43.txt` shows `routed MB = 75.20` for every layer including 0), and the norm *roles* are correct:

- `vm_lower_ds41.cpp:347` `RmsF32("attn_norm.weight", "arq,ars<ac")` — attention input
- `vm_lower_ds41.cpp:458` `RmsF32("ffn_norm.weight", "fr,frq,frs<fc")` — FFN input
- `model.py:935-936` has exactly `attn_norm` and `ffn_norm`; there is **no** `post_attention_norm` / `post_ffw_norm` (the residual is folded into `hc_post`), so the `post_norm_tail` peephole (`vm_engine.cpp:3387-3405`) is correctly not used.

**But the mHC coefficients are wired one block too late.** `model.py:970-996` is a pipelined dataflow:

```python
def forward(self, x, start_pos, pre_mix, image_mask, *attn_args):
    residual = x
    attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, ...)   # from the block input
    x = self.hc_pre(x, pre_mix)        # <-- pre_mix = ARGUMENT (previous block's ffn_pre)
    x = self.attn_norm(x); x = self.attn(x, ...)
    x = self.hc_post(x, residual, attn_post, attn_comb)
    residual = x
    ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, ...)
    x = self.hc_pre(x, attn_pre)       # <-- this block's ATTN_PRE (not ffn_pre)
    x = self.ffn_norm(x); x = self.ffn(x, image_mask)
    x = self.hc_post(x, residual, ffn_post, ffn_comb)
    return x, ffn_pre                  # carried to the next block
```

with `Transformer.forward` seeding `pre_mix = make_identity_pre_mix(h, 4)` (one-hot on copy 0, `model.py:1162-1166`) and collapsing the final stream with `h = layer.hc_pre(h, pre_mix)` (`model.py:1271`) using the **last** block's `ffn_pre`.

The lowering instead binds:

```cpp
// vm_lower_ds41.cpp:342-345 (attention)
hs.phase({{vm::HcActScale, "hc_attn_scale.weight", "apre,apost,acomb<amx"}});
hp.phase({{vm::HcReduce, "", "ac<$hc,apre"}});            // <-- model.py wants the PREVIOUS block's fpre
// vm_lower_ds41.cpp:450-453 (FFN)
hs.phase({{vm::HcActScale, "hc_ffn_scale.weight", "fpre,fpost,fcomb<fmx"}});
hp.phase({{vm::HcReduce, "", "fc<$hc,fpre"}});            // <-- model.py wants THIS block's apre
// vm_lower_ds41.cpp:506-509 (head)
h.phase({{vm::HcReduce, "", "hcur<$hc"}});                // <-- model.py wants the LAST block's fpre; here: none
```

| site | `model.py` coefficient | `vm_lower_ds41.cpp` coefficient | verdict |
|---|---|---|---|
| attention `hc_pre` | previous block's `ffn_pre` (identity one-hot for block 0) | this block's `apre` | **MISMATCH** |
| FFN `hc_pre` | this block's `attn_pre` | this block's `fpre` | **MISMATCH** |
| head `hc_pre` | last block's `ffn_pre` | none (unweighted) | **MISMATCH** |
| attention `hc_post` | `attn_post`, `attn_comb` | `apost`, `acomb` | correct |
| FFN `hc_post` | `ffn_post`, `ffn_comb` | `fpost`, `fcomb` | correct |

The kernel *math* is right — `vj_ds41_hc.hip:30-37` is an exact transcription of `y[d] = Σ_k pre[k]·x[k][d]` — so the failure is purely the operand choice. The comment at `:505` ("the collapse uses the last FFN's pre-mix") shows the intent was correct; the implementation lost it. `w6-dspark-m6/DSPARK_SPEC.md` §2 independently flags the same skew: *"the FFN uses the pre-mix produced by this block's attention mixer; the next block's attention uses `ffn_pre`"*.

**Exact fix:** carry the coefficient across launches as a layer-scoped value, exactly as `$hc` is carried.

1. `vm_lower_ds41.cpp:345` → `hp.phase({{vm::HcReduce, "", "ac<$hc," + (li == 0 ? "$premix0" : "prev_fpre")}})`; append `prev_fpre = "fpre"` at the end of each iteration; emit `$premix0` once in a prologue launch as the one-hot `[1,0,0,0]` vector (a 16-byte host write, `host_writes` already exists at `:256`).
2. `:453` → `hp.phase({{vm::HcReduce, "", "fc<$hc,apre"}})`.
3. `:508` → `h.phase({{vm::HcReduce, "", "hcur<$hc,prev_fpre"}})`, and the packed kernel must read the coefficient at `pre + t*4`, which `vj_ds41_hc_pre` already does (`:35-37`).
4. Add a `rank_local_mismatch` unit test: a 2-block fake model where `apre == fpre` (so the current code passes) versus `apre != fpre` (so it must fail) — cheap, CPU-only, and it is the only check that catches this class.

#### 4(b) KV-source vs KV-consumer — **PASS**

`config.json` + `model.py:637-663`:

- `kv_source_layers = [2,8,14,20]` own a `Compressor` **and** a `compress_kv_cache`; `is_kv_source` gates `self.compressor = Compressor(...)` (`model.py:660-661`).
- `index_source_layers = [2,8,14,20,24,28,32,36]` own an `Indexer`; **the index key comes from the source layer** — `model.py:622`: *"compress_ratio > 0 does not mean the layer compresses its own KV: only kv_source_layers do, the rest read that same cache."*
- `SharedAttentionRuntime` (`model.py:1169-1185`) is the hand-down slot: *"every source writes before its consumers read, so one slot each is enough."*

The lowering honours this: `pool = L.t.count("attn_comp_kv.weight"[quote removed]"indexer.attn_k.weight")` (`:371`) distinguishes the index-key **owner** from a consumer that scores against the source's cache. `dry_full43.txt` confirms numerically: `cmp MB` is 5.57 only on layers 2/8/14, 2.79 on 20, **0.00** on all 35 consumers; `idx MB` is 3.19 on the 8 sources and 0.00 elsewhere.

Quantified saving from the sharing (per rank, per token): naive all-layers-own-a-cache = 482.3 MB compressed-KV + 211.7 MB indexer; actual = 68.2 + 45.1 MB → **≈ 580.8 MB/rank/token saved**, i.e. **−1.34 ms** at 434 GB/s. This is *already in* the 3,635.7 MB figure — it is why the plan is 748 launches and not ~808.

**Latent defect found while checking:** `Attention.__init__` builds `wo_a = ColumnParallelLinear(n_heads*head_dim//n_groups, n_groups*o_lora_rank, dtype=bf16)` = `ColumnParallelLinear(4096, 8192)` and `wo_b = RowParallelLinear(8192, 5120)`. Both assert `features % world_size == 0`; **8192 % 3 = 2**, and `32768 % 3 = 2` for `wq_b` too. The reference inference code therefore **cannot run DS41 at TP=3** — 8192 and 32768 are only divisible by 1, 2, 4, 8. `n_local_groups = 8 // 3 = 2` covers only 6 of 8 groups, yet `vm_lower_ds41.cpp:285` passes the global `groups = 8` and `pack_wo_a` sizes the weight at `8·1024·4096·2 = 67.1 MB` (a full 8-group image) while a TP=3 rank can own at most 2 groups (16.8 MB). `vm_engine.cpp:594-597` has an escape (`VEGAJET_REPLICATE_MIXER`) for exactly this ("head/group geometry not evenly shardable") — DS41 should either take it or move to TP=2/4.

#### 4(c) Redundant WG writes — **mixed**

| output | producer | unique writes? | redundant compute? |
|---|---|---|---|
| `apre/apost/acomb`, `fpre/fpost/fcomb` | `vj_ds41_hc_split_sinkhorn`, grid `cdiv(n,64)` = **1 WG at M=1** (`vm_ds41_dispatch.cpp:66`) | yes — 1 thread per token (`vj_ds41_hc.hip:23-27`) | no, but **1 WG of 64 threads on a 240-CU card**, running 20 Sinkhorn iterations of 16 elements in one thread |
| `ac`, `fc`, `hcur` | `vj_ds41_hc_pre`, grid `(cdiv(5120,256)=20, n)` (`:79`) | yes — one `d` per (block, token) (`vj_ds41_hc.hip:35-37`) | no |
| `$hc` | `vj_ds41_hc_post`, grid `(20, n)` (`:93`) | yes — 4 outputs per thread, disjoint (`vj_ds41_hc.hip:44-52`) | no |
| `kvb`, `ob` | `vj_ds41_f32_to_bf16`, grid `cdiv(n,256)` (`:103`) | yes — one index per thread | no |
| **`an`, `fn`** | `HcNorm` with `HcFlat`, inside the Mla/Ffn launch (`vj_universal_vm.hip:765-772`) | yes (write loop strided by `nwg`) | **YES — the RMS sum is recomputed in full by every WG**: `for (i = tid; i < R*C; i += kThreads) ss = fma(x[i],x[i],ss)` runs per workgroup over all 20,480 elements before `block_sum`. On a 240-WG launch that is 240 × 20,480 = 4.9 M loads for a 20,480-element statistic. This is the same "tiny op spread over 240 WGs" shape as Ling's L2 `Norm/HC/Q` bucket (2.610 ms, 19.0 %). |
| `ids`, `wt`, **`k_eff_out`** | `vj_router_sqrtsoftplus_topp.hip:125` | **`k_eff_out[tok]` is written by every participating thread group** on the token, and there is no `if (blockIdx == 0)` guard; `top_ids`/`top_w` are index-guarded so they are unique | minor (1 word), but the engine must allocate a scratch word for it — noted in w24/REPORT.md §3.2 |

**Verdict on the Ling-F3 shape** ("all 512 WGs redundantly writing `fn_q/fn_sc`"): **not reproduced**. Every DS41 output has exactly one writer. The residual defect is redundant *compute* in `hc_norm` HcFlat and the 1-WG `hc_split`. **Fix for the reduction:** give `hc_norm` HcFlat the same one-WG-computes / broadcast-via-LDS pattern `hc_post_op` already uses (`vj_universal_vm.hip:798-816`: `__shared__ float inverse[64]`, wave 0 reduces, all waves reuse), or fold the reduction into the 1-WG `hc_split` launch where it costs nothing.

#### 4(extra) — `VmEngine::create` will refuse a DS41 plan (code-read, not executed)

DS41 satisfies `is_ihc_mla_family` (`vm_lower_hy4.cpp:62-66`): `hc_streams = 4 > 1`, `hc_rank` is never assigned so it is 0 (`model_desc_from_source.cpp:132`), and every mixer is `Mla`. The iHC binder at `vm_engine.cpp:2812-2827` therefore claims every non-standalone `HcReduce`/`HcPost` and demands a `hc_<site>_base.weight` / `hc_<site>_scale.weight` pair derived from `role`:

```cpp
const std::string pre = glob ? role.substr(1) : role;
const uint64_t base = wva(glob ? -1 : l.layer, pre + "base.weight"), …
if (!base || !scale) return fail("layer " + std::to_string(L) + ": " + role + "base / scale not bound");
```

The head launch is `Kernel::Attn` (not standalone) with `roles = {""}` (`vm_lower_ds41.cpp:508`), so `pre = ""` → `wva(-1, "base.weight")` → 0 (`:1828-1836`) → **`fail`**. Consistent with w24/REPORT.md §7.2 ("`VmEngine::create` on a DS41 plan was never run"). Two clean exits: give the DS41 head/mHC launches a real `hc_<site>_` role prefix, or add `&& !is_ds41(d)` to the `ihc` test at `:2537`. I have **not** executed this path; it is read from code and flagged as such.

---

### Trap 5 — DSpark `mtp.0/1/2` parity — **FAIL (hard blocker)**

**There is no `eh_proj`.** The brief's premises (concat order, `shared_head_norm`) do not exist in this checkpoint; the real DSpark is a three-stage block chain. `model.py` ground truth:

| # | property | `model.py` truth | w6 (`dspark_model.py`, `DSPARK_SPEC.md`) | w24 / w28 |
|---|---|---|---|---|
| b | concat / projection | **No `eh_proj`.** `main_hidden = torch.cat(main_hiddens, dim=-1)` of 3 × `h.mean(dim=2)` in **ascending layer order [37, 38, 39]** (`:1262-1275`), width **15,360**; then `main_x = main_norm(main_proj(main_hidden))` (`:1132`), `main_proj = Linear(15360, 5120)` (`:1117`) | matches (§2 step 1) | **NOT IMPLEMENTED** |
| c | hidden source | the **attention input** of layers 37/38/39 — `h` *before* `hc_pre`/`attn_norm`, averaged over the 4 hc copies. `model.py:1267` comment: *"the MTP head reads the attention input of its target layers, not their output"* | matches | **NOT IMPLEMENTED** |
| d | `shared_head_norm` | **does not exist.** The two norms are `main_norm` (stage 0, `RMSNorm(5120, norm_eps=1e-20)`, `:1118`) and `norm` (stage 2 only, `:1123`, `:1151`). Neither is a "shared head norm", and neither takes an eps other than `1e-20` | matches | **NOT IMPLEMENTED** |
| e | `rope_pos` | `DSparkAttention`: `main_freqs_cis = freqs_cis[start_pos : start_pos+seqlen]` for the main KV (`:1042`); `freqs_cis = freqs_cis[start_pos+seqlen : …+block_size]` for q and kv, i.e. **`start_pos+1 … start_pos+5`** (`:1057`); the output gets the **inverse** RoPE (`:1072`, `inverse=True`). `compress_ratio == 0` is asserted (`:1036`) so the compressor RoPE (`compress_rope_theta = 160000`) is **never** used in DSpark — plain `rope_theta = 10000` + YaRN(factor 16, β 32/1, orig 65536) | matches (§2 step 3) | **NOT IMPLEMENTED** (no `main_x` RoPE, no block RoPE, no inverse RoPE) |
| f | TP=3 vocab argmax | `forward_head` uses `self.head(..., full_logits=True)`, and `ParallelHead.forward` **all_gathers** the 3 vocab shards then concatenates (`:1015-1022`) → one **full 129,280** logits vector on every rank, then `logits[:, i].add_(logits_bias)` and `sample()`. It is *not* a TP argmax reduce. w24's `reduce_argmax_op` (`vj_universal_vm.hip:1297`) reduces 8-byte `(max, idx)` pairs — equivalent for greedy, but the markov bias **must be added per shard before the reduce**, and w24's head launch has no bias term at all (`:511` `ReduceArgmax, "", "<!logits"`) | w6 models the 8-byte BAR0 mailbox identically | **partially**: TP3 argmax exists, the bias does not |
| g | draft mechanism | 3 × `DSparkBlock` with `dspark_block_size = 5`, 128 routed / top-3 MoE (`get_moe_config`, `:142-149`), `dspark_markov_rank = 256`, `dspark_noise_token_id = 128799`; `forward_embed` seeds `draft_ids = [y, noise×4]`; `forward_head` runs a **5-step autoregressive Markov loop**: `logits_bias, markov_embed = markov_head(output_ids[:, i])`; `logits[:,i] += logits_bias`; `output_ids[:,i+1] = sample(...)` (`:1149-1156`), then `confidence_head(cat[x, markov_embed])` (`:1157-1158`) | matches (§2 step 4) | **NOT IMPLEMENTED** |
| h | shared-expert width | **exactly `moe_inter_dim = 2304`** — `self.shared_experts = Expert(args.dim, args.moe_inter_dim, swiglu_limit=args.swiglu_limit)` (`:889`), the *same* `Expert` class, *same* `swiglu_limit = 10.0`, *same* clamp order (`:847-852`: `up` clamped `±10`, `gate` clamped from above at 10). **But the weight format differs**: routed experts are `float4_e2m1fn_x2` (`:874,880`), the shared expert takes `dtype = None → default_dtype = fp8_e4m3` (`:218`, `:1194`). Combination is an **unweighted `y += self.shared_experts(x)` after the TP all-reduce** (`:902,905`); the routing weight is applied to `silu(gate)*up` **before** `w2` (`:851`) | matches | width ✓, format handled by the `w4` repack set (`:299-302`) + `vj_moe_dot8_swl10` |

**The blocker, stated precisely.** All five DSpark-head tensors are classified by name and then never used:

```
models/ds41_names.cpp:57  {"main_proj.weight",        "mtp_main_proj.weight",  Group::Mtp}
models/ds41_names.cpp:58  {"main_norm.weight",        "mtp_main_norm.weight",  Group::Mtp}
models/ds41_names.cpp:60  {"markov_head.embed.weight","mtp_markov_embed.weight",Group::Mtp}
models/ds41_names.cpp:61  {"markov_head.head.weight", "mtp_markov_head.weight", Group::Mtp}
models/ds41_names.cpp:62  {"confidence_head.proj.weight","mtp_confidence.weight",Group::Mtp}
```
`grep -rn "mtp_main_proj\|markov_head\|mtp_confidence" w24/src w28/src --include=*.cpp` returns **only** `w28/core/vm_lower_ds41_report.cpp:100` and `:259` — both inside the *byte-accounting* table. No `push()`, no `Launch`, no opcode. `load_ds41_spec` collects the 3 MTP blocks (18 launches each, confirmed by `dry_full43.txt`) but nothing ever projects `main_hidden`, nothing seeds the draft embed, nothing runs the 5-step Markov loop, and nothing scores confidence.

**Consequence:** the drafter, if wired to the current plan, drafts from an uninitialised stream and the trunk-side accept is structurally impossible → `accepted = 0`, `mean_accept = 0.00`. **This is Ling F1 reproduced before a single GPU run.** Ledger rule #2 is pointed exactly here: *"NEVER rely on CPU-only unit tests of isolated kernels to assume end-to-end plan wiring is correct."*

**Exact fix, in dependency order:**
1. `Transformer.forward`-side tap: emit an M=1 op after layer 36/37/38 that stores `mean(h[0..3][d])` into three `$main_hidden` slots (a 3 × 5120 f32 scratch, `host_writes` += `$main_hidden`). Add a `Ds41Aux` tag `kTagMainTap` → one 20-WG kernel, +3 launches/token, +0.036 ms.
2. `forward_embed`: `main_x = main_norm(main_proj(main_hidden))` — a 15360 → 5120 fp8 GEMV (78.6 MB/rank) + `RMSNorm(5120, 1e-20)`. One Ffn launch.
3. `DSparkAttention`: the `main_kv` seeding write and the block KV must be RoPE'd at `start_pos+1 … start_pos+5` — the existing `vj_mla_kv_ring` already takes `start_pos` as a patched kernarg (`vm_ds41_dispatch.cpp` `pos_off`), so extend its slot to `(pos + 1 + i) % window`.
4. `forward_head`: 5 × (`markov_head.embed(id)` → `markov_head.head` full-vocab GEMV → add bias → argmax) + `confidence_head`. Note `ParallelHead(vocab, 256)` is **fp32** (`:1008`), so the bias GEMV is 44.1 MB/rank **per iteration** — see Win 8.
5. `SessionE` 8-byte BAR0 mailbox: add the bias on the owning shard **before** `reduce_argmax_op`'s reduce, or the reduce must carry a second word.
6. Gate it behind `VJ_DS41_DSPARK=0|1` (Trap 6) so `accepted`/`mean_accept` can be measured with and without.

---

### Trap 6 — A/B isolation toggles — **FAIL**

`grep -rn "VJ_DS41" w24/src w28/src` returns 13 hits, none of them an optimization toggle:

| hit | what it is |
|---|---|
| `tests/test_vm_lower_ds41.cpp:3,17`, `cmake/lanes/ds41_step0.cmake:30-35` | `VJ_DS41_FIXTURE` — the test fixture path |
| `core/vj_ds41_day1_guards.hpp:361-363` | `VJ_DS41_STRICT_STRAIGHT` — a fallback hard-stop guard |
| `ops/kernels/vj_ds41_hc_math.hpp:7,9` | a `#define` macro, not an env var |

The 60 `VJ_*` variables wired into `vm_engine.cpp` are all Ling / HY4 / Qwen4-Exp:

```
VJ_LING_INPUT_BATCH  VJ_HY4_BATCH{,_M,_PREFILL,_VERIFY}  VJ_HY4_FAST_BATCH  VJ_HY4_STRAIGHT
VJ_Q2_DOT8  VJ_Q3_DOT8  VJ_Q4_DOT8  VJ_Q4_A8  VJ_Q8_DP4A  VJ_IQ_PACKED
VJ_VM_NO_STRAIGHT  VJ_VM_NO_STRAIGHT_MOE  VJ_VM_NO_VERIFY_STRAIGHT  VJ_VM_IHC_STRAIGHT_HEAD_Q8
VJ_BAR0_AR_BATCH (default off)  VJ_AQL_CHAIN  VJ_AQL_NO_FENCE  VJ_SUBMIT_HEAD  …
```

**X-Ray is present and does cover standalone dispatches** — `VJ_VM_OP_PROFILE` (`vm_engine.cpp:566`) and `VJ_XRAY_JSON`, with `xray_launch_symbols` / `xray_launch_plan_index` populated in the standalone branch (`:3798-3800`). That half of Rule #4 is satisfied.

**Why this is the trap the ledger cares about.** Ling's Pass-4/4b–4g sequence was six consecutive broken live runs because four unverified kernels were stacked in one pass (Rule #4, Rule #2). DS41 is *worse positioned*: it ships 344 `vj_ds41_hc` + 43 `vj_ds41` router + 43 `wo_a` + 43 `ring_write` + 5 `cand` launches with **no way to enable them one at a time**, and none of them has ever run.

**Exact fix — seven toggles, all defaulting to `1`:**

| variable | gates | why it must exist |
|---|---|---|
| `VJ_DS41_HC=0` | `kTagHcSplit` + `kTagHcPre` + `kTagHcPost` → fall back to the in-launch `HcReduce`/`HcPost` form already written in the `!hc_ok` branches (`:348-350`, `:485-487`) | isolates Trap 4a |
| `VJ_DS41_AUX=0` | `kTagBf16` (`f32_to_bf16`) — both the `kvb` and `ob` casts | isolates Fusion 4's predecessor |
| `VJ_DS41_OLORA=0` | `kTagWoA` → the `!olora_ok` fallback (`:426-429`) | isolates the grouped wo_a (whose TP=3 group geometry is unverified, §4b) |
| `VJ_DS41_KVRING=0` | `kTagRingWrite` → the inline `PagedKvStore` form (`:412`) | isolates Trap 2's `pos` patch |
| `VJ_DS41_ROUTER=0` | `kTagRouter` → inline `MoeRouterTopK` (`:470`) | isolates the sqrtsoftplus/noaux-tc router |
| `VJ_DS41_CAND=0` | `kTagCandSelect` / `kTagCandApply` | isolates the two-level candidate selection (never numerically checked — w24/REPORT.md §3.4) |
| `VJ_DS41_DSPARK=0` | the whole Trap-5 head added above | the only way to measure `accepted` with/without the drafter |

Implementation: all seven read once in `load_ds41_spec`'s caller and drive the existing `hc_ok` / `router_ok` / `olora_ok` / `ring_ok` / `cand_ok` booleans (`:307-311`), which the `need(...)` gap machinery already understands — i.e. `VJ_DS41_X=0` turns a kernel into a *named gap* rather than a silent skip, which is exactly the `ds41_guards` contract.

---

## PART 2 — Hidden wins and launch-fusion architecture

### 2.1 The architecture, exactly

| parameter | value | consequence |
|---|---|---|
| `dim` / `moe_inter_dim` | 5120 / 2304 | |
| `n_layers` / `n_mtp_layers` | 40 / 3 | 43 lowered blocks |
| `n_heads` × `head_dim` | 64 × 512 | 1 shared KV head (MQA), latent = K = V |
| `q_lora_rank` / `o_lora_rank` / `o_groups` | 1280 / 1024 / 8 | `dg = 64·512/8 = 4096` |
| `n_routed_experts` / `n_activated_experts` | 384 / 6 | (`dspark`: 128 / 3) |
| `score_func` / `route_scale` / `swiglu_limit` | sqrtsoftplus / 1.5 / 10.0 | `torch.softplus(x·W/gate_temp).sqrt()` |
| `hc_mult` / `hc_sinkhorn_iters` | 4 / 20 | `mix_hc = 24`, `hc_dim = 20480` |
| `window_size` | 128 | ring KV |
| `kv_source_layers` | `[2,8,14,20]` | 4 compressor owners |
| `index_source_layers` | `[2,8,14,20,24,28,32,36]` | 8 indexer owners |
| `engram_layer_ids` | `[1,14]` | 2 engram injections |
| `compress_ratios` | `[0,0,2×18,1×19,0,0,0]` | layers 0,1 window-only; 2–19 ratio-2; 20–39 ratio-1 |

Corrected shapes I had to fix against the brief (both matter for the byte accounting):

- the mHC mix GEMV is **20480 → 24**, not 5120 → 24 — `hc_attn_fn = Parameter(24, 4·5120)` fp32 = **1.966 MB**, not 480 KB. Two sites × 43 layers = **169.1 MB/token**, replicated on all 3 ranks = 507 MB.
- `wo_a` is `ColumnParallelLinear(n_heads·head_dim/n_groups = 4096, n_groups·o_lora_rank = 8192)`, i.e. block-diagonal over `8 × [1024, 4096]` — **not** `8 × 128 × 1024`. Total 67.1 MB bf16 globally, 16.8 MB per TP=3 rank.

### 2.2 Launch and AQL accounting

| | M=1 | M=6 (DSpark, block=5) |
|---|---|---|
| backbone launches | **748** (`dry_full43.txt`, sums exactly) | 748 |
| + head + 3 MTP blocks | +1 + 54 = **803** | 803 |
| AQL dispatch packets (1 per Launch) | 803 | 803 |
| + `kfd_step_inputs` copy packet | +1 | +1 |
| + `BARRIER_AND` (`submit_batch`) | +1 | +1 |
| **packets per submission** | **804** | **804 per `step()`, × 6 submissions = 4,824** |
| vs the 2,048 kernarg-slot cap | 39 % — fits | 6 × 39 % — fits only because `step_batch` serialises (`:8136-8146`) |
| one-chunk M=6 | — | 4,824 → **fails at 2,049**, 2.35× over |

Nothing in the DS41 plan scales with M: every one of the 6 `Ds41*` packers puts the row count in `grid_x`/`grid_y`/`grid_z` **of the same single packet** (`vm_ds41_dispatch.cpp:66,79,93,103,124,128-150,164,205,216`). The M-scaling risk is entirely in the bytecode `Mla`/`Ffn` blocks, which have no batched kernel for `LatentAttention` (present in **every** DS41 layer, `:415`) and therefore fall to the per-row interpreter (`:5691-5693`, `:10076-10200`).

**Calibrated per-token cost.** Anchor: ledger L2, Ling at 355 launches measured `standalone+launch = 5.15 ms` of `13.77 ms` → **14.5 µs/launch**; w24/REPORT.md:22 independently quotes **~10 µs**. I use **10–14.5 µs, centre 12 µs**.

| component | M=1 | basis |
|---|---|---|
| launch gap + tiny-kernel exec | **8.0 – 11.6 ms** (803 × 10–14.5 µs) | Ling L2 |
| HBM2 floor on rank 0 | **8.38 ms** | 3,635.7 MB (`dry_full43.txt:49`) ÷ 434 GB/s (Ling L2 GemvQ8 measurement) |
| **projected total** | **≈ 17.4 ms → ≈ 57 tok/s** | additive, because Ling's X-Ray shows the launch bucket is **exposed**, not hidden behind streaming (37.4 % of GPU time in a separate bucket) |

**This is a calibrated projection, not a measurement** — no DS41 kernel has ever executed (w24/REPORT.md:10). Ledger rule #5 applies.

The point is structural, not numerical: the plan is **launch-bound**. 803 launches cost as much as the entire memory-bound floor. Fusion is not an optimization here, it is the whole ballgame.

### 2.3 Ranked hidden-win table

Ranked by `ms/tok` gain ÷ risk. Launch deltas are exact (from §2.2); byte deltas are from `config.json` + `model.py` shapes; `ms` = launch-delta × 12 µs (range in brackets) + byte-delta ÷ 434 GB/s.

| rank | win | launch Δ | launches/token (→ AQL packets per submission) | bytes saved (per rank, per token) | honest `ms/tok` | risk / blocker | order |
|---|---|---|---|---|---|---|---|
| **1** | **Fusion 1 — `vj_ds41_hc_pre_fused`**: `HcNorm + mixes GEMV + Sinkhorn-20 + hc_pre + RMSNorm + quant` in 1 launch | **−172** (−4/layer: `{Mla-front, hc_split, hc_pre}` → 1 at the attention site and `{Ffn-front, hc_split, hc_pre}` → 1 at the FFN site, i.e. 2 sites × −2 × 43; kills the 86 `hc_split` + 86 `hc_pre` launches *and* absorbs both 86-launch `HcNorm+GemvF32` front-ends) | 803→631 / 632 per submission | 24.66 MB activation (the 80 KB hc stream stays in LDS as bf16; `an` write+read + `ac` write+read) | **−2.06 ms** (−1.72…−2.49) **−0.057** = **−2.12 ms** | needs Trap-4a fixed first or it fuses the wrong coefficient; the fused kernel must fit `.text ≤ 24,576` — the existing mla block is already 24,120/24,576 | **1** |
| **2** | **Fix Trap 2** (`pos_patches` on every path) | 0 | — | — | **0 ms**, but without it prefill corrupts the KV ring and `cand` mis-gates | none — 20-line refactor | **1 (before any GPU run)** |
| **3** | **Fusion 4 — `wo_a` + `wo_b` LDS fusion @M=1**: block-diagonal `wo_a` `8×[1024, 4096]` → `oa` (1024 bf16 = **2 KB**) in LDS → `wo_b` (8192→5120) | **−86** (−2/layer: kills the `ob` `f32_to_bf16` launch 43 and `wo_a` 43) | 631→545 / 546 per submission |54 | 10.66 MB (`o` 131 KB write + bf16 read 65 KB + `oa` 33 KB + quant 18 KB per block) | **−1.03 ms** (−0.86…−1.25) **−0.025** = **−1.06 ms** | `wo_a` group geometry is unsound at TP=3 (§4b) — must decide 2-groups-per-rank vs `VEGAJET_REPLICATE_MIXER` first | **2** |
| **4** | **Fusion 2 — `vj_ds41_hc_post_fused`**: `BAR0 AR + hc_post` folded into the `wo_b` / MoE-down epilogue | **−86** (−2/layer: `hc_post` 86) | 545→459 / 460 per submission | 5.28 MB (`mo` 20 KB + `cm`/`sd` 40 KB, write+read) | **−1.03 ms** (−0.86…−1.25) **−0.012** = **−1.05 ms** | **prefer the *consumer* prologue over the producer epilogue**: folding into the epilogue needs an intra-launch grid barrier between the AR and `hc_post` (`~5-10 µs`), whereas computing `$hc` at the top of the next `Mla`/`Ffn` launch is barrier-free and removes the same launch. The pattern already exists (`vj_vm_straight.hip:1775-1788` `ar_tile_hcpost_ss`) | **3** |
| **5** | **Win 7 (new) — Engram `wkv` TP-shard** | 0 | — | **209.8 MB** (6144 × 25600 fp8 = 157.29 MB per engram layer, ×2 layers, ÷3 ranks) | **−0.48 ms** | `wkv` output is `[hc_mult·dim | dim] = 25600`; `key` is only consumed as a **per-(token,hc-copy) dot** (`model.py:359-365`), so shard by hc copy, reduce 4 scalars over BAR0 (~18 µs) + shard `value` normally. Correctness-preserving by linearity | **4** |
| **6** | **Win 8 (new) — DSpark Markov-head shortlist (w21)** | 0 | — | **164.7 MB** (5 iter × 43,093 rows × 256 f32 = 220.6 MB → 55.9 MB at the 32,768 row shortlist, 25.3 %) | **−0.38 ms** | lossless **for a drafter** (a proposal outside the shortlist can never be accepted); w21 verified round-trip + 8 parity cases. Needs Trap 5 wired first | **5** |
| **7** | **Win 5 — `t=0` async Engram prefetch (layers 1, 14)** | 0 | — | 0 bytes moved, **314.57 MB of reads** lifted off the critical path | **−0.15…−0.29 ms** | cheapest change in the list — host-only, zero kernel risk. `engram_step` currently runs **before** `t_gpu0` (`vm_engine.cpp:7407`) as 24 sequential `preadv2` per layer (`:7020-7055`); submit `io_uring` `O_DIRECT` for L1 and L14 at `t=0`, consume before each layer's `EngramRows`. Hides 100 % behind L0…L0 / L0…L13 compute | **2 (do with Fusion 4)** |
| **8** | **Win 6 — KV-sharing consumer savings** | 0 (already counted in 748) | — | **580.8 MB** already saved vs a naive all-layers-own-cache plan | 0 (banked) | verified correct, §4b. **No further hidden win here** — but see the TP=3 group-geometry defect below | — |
| **9** | **Fusion 3 — shared expert as expert #7 of `k=7`** | **0** — already one launch, 4 GEMV ops in `Ffn` #22 (`:469-475`) | 459 / 460 per submission (unchanged) | **0** — routed 61.93 MB + shared 17.69 MB = 79.63 MB either way | **0.00 … −0.05 ms** | **BLOCKED by weight format.** Width/activation/clamp all match exactly (§Trap-5(h)), but routed = `float4_e2m1fn_x2` (VJ_Q2/Q3_DOT8) and shared = `fp8_e4m3` block-scaled (VJ_Q4_DOT8). A single `k=7` dispatch needs one common format; unifying to Q3 costs the routed stream bytes, unifying the shared expert to Q2/Q3 degrades the one expert every token uses | **last** |
| **10** | **Win 10 (new) — mHC mix weights → bf16** | 0 | — | **84.5 MB** (`hc_attn_fn`/`hc_ffn_fn` are fp32 `[24, 20480]` = 1.97 MB × 86 = 169.1 MB, replicated ×3) | **−0.19 ms** | accuracy decision, not free: `model.py:940` deliberately builds them under `set_dtype(torch.float32)`. Also worth noting the absurdity — 169 MB/token to produce 2,064 numbers | — |

**Cumulative after the three requested fusions:**

```
803  − 172 (F1)  − 86 (F4)  − 86 (F2)  =  459 launches/token   (= 460 AQL packets per submission)
459 × 12 µs = 5.51 ms  +  8.38 ms HBM  ≈  13.9 ms  →  ≈ 72 tok/s  (from ≈ 57)
```

That is a **+26 % tok/s** win for roughly 6 launches' worth of glue code per layer and **no new numerics** — the strongest argument in this report. Note that F1's `−172` is the *conservative* accounting (the fused launch replaces three launches per mHC site but does not also swallow the following `q_a`/`gate/up` launch). The aggressive form, which does swallow it, is step 7 below.

### 2.4 Getting from 459 to ≤ 180

The three requested fusions are necessary but **not sufficient**. The remaining 459 launches break down as (per base layer, after F1/F2/F4): `Mla` ×3, `KvRing` ×1, `Index` ×2, `Router` ×1, `Ffn` ×2, plus `Engram`/`Cand` on their layers. Reaching ≤ 180 needs five more merges, in increasing risk. Note that **`Fusion 3` does not appear here** — it removes zero launches (§2.3 rank 9), so it cannot contribute to the target:

| step | merge | mechanism | launches | Δ |
|---|---|---|---|---|
| 5 | `KvRing` write → the `Mla` attention launch (`kTagBf16(kvb)` + `kTagRingWrite`, both 43) | `PagedKvStore` is already an opcode the `Mla` block runs; the only reasons they are separate launches are the bf16 weight format and the patched `start_pos` kernarg — both fit inside one launch's register/LDS budget | 459 → 373 | −86 |
| 6 | `Router` → the `Ffn` front launch (epilogue of `GemvF32(ffn_gate_inp)`) | needs an intra-launch grid barrier between the 5120→384 logits GEMV and the top-6 scan (~5 µs), OR compute the router logits in the *previous* launch's tail | 373 → 330 | −43 |
| 7 | F1's fused launch → the following `Mla`/`Ffn` launch (absorbs the `q_a`/`kv` and `gate/up` GEMVs) — the "aggressive F1" | a real half-megakernel front; `.text` is the binding constraint (the mla block is at 24,120 / 24,576 B already — this needs the gate relaxed or the mHC coefficient math moved into a shared header with `--inline` discipline, which is exactly what cost w24 two rejected attempts, REPORT.md §3.5) | 330 → 244 | −86 |
| 8 | merge the two `Index` halves per side layer, and fold `cand_select`/`cand_apply` into the `Index` launch | the pre-index half only splits off because the indexer needs the q-LoRA residual; a grid barrier covers it. 8 side layers × 1 + 5 cand | 244 → 231 | −13 |
| **9 (target)** | **4 launches per layer**: `(attn front + attention)`, `(o-proj + AR + hc_post)`, `(ffn front + router)`, `(MoE + AR + hc_post)` | a 4-way split keeps each kernel's `.text` inside the existing 24,576 B gate | **43×4 + 1 head + 2 engram ≈ 175** | −56 |
| 10 (stretch) | **2 launches per layer** — `L1` whole attention half (`HcNorm→mixes→Sinkhorn→hc_pre→Rms→Quant→q_a/kv→Rms×2→[compressor/indexer]→QkNormRope→KVring→LatentAttention→Rms×2→bf16→wo_a(LDS)→Quant→wo_b→ArTile→barrier→hc_post`), `L2` whole FFN half (§2.5) | needs `.text` budget it does not have today | **89** | −86 |

**Verdict on the ≤ 180 target: reachable at step 9 (≈ 175), and 89 is reachable at step 10 only after the code-size gate is renegotiated.** The honest blocker on the whole ladder is not launches, it is **`.text ≤ 24,576 B` per kernel** (w24/REPORT.md §5.2) — `vj_universal_vm`'s mla block is already at 24,120 B of 24,576, i.e. 98 % full. Steps 5–8 (→ 231) are safe inside the current gate and already deliver a **3.5× launch reduction** from 803.

### 2.5 The 2-launch-per-layer design, and why it is the right end state

```
Launch L1 (attention half), one grid, in-kernel grid_barrier between phases:
  HcNorm(HcFlat, one-WG reduce + LDS broadcast)   ->  GemvF32 mixes [20480,24]
  -> hc_split_sinkhorn [1 WG]                      ->  hc_pre (carried coefficient)
  -> RmsF32(attn_norm) -> QuantizeF32              ->  GemvQ8Dp4a(q_a)[5120,1280], GemvQ8Dp4a(kv)[5120,512]
  -> RmsF32(q_a_norm), RmsF32(kv_norm)             ->  [compressor + indexer, source layers only]
  -> QkNormRopeKv                                   ->  ring_write (patched start_pos)
  -> LatentAttention                                ->  Rms x2  ->  f32_to_bf16
  -> wo_a (8 x [1024,4096]) -> oa in LDS (2 KB)    ->  QuantizeF32 -> wo_b [8192,5120]
  -> ArTile                                         ->  grid_barrier
  -> hc_post                                        ->  emit mix coeffs for the next block

Launch L2 (FFN half):
  HcNorm -> mixes -> Sinkhorn -> hc_pre -> RmsF32(ffn_norm) -> GemvF32(ffn_gate_inp)
  -> sqrtsoftplus top-6 (+ noaux_tc bias)          ->  gate/up (routed k=6 + shared)  -> SwiGLU(limit 10)
  -> down (routed + shared) -> MoeExpertCombine    ->  ArTile -> grid_barrier
  -> hc_post                                        ->  emit ffn_pre for the next block
```

Why this shape, and not the D10 megakernel: **2 launches per layer is 89 packets/token — 4.3 % of the 2,048 cap**, so it is nowhere near the D2/HY4-`M=64` hazard (which died at 3,300 packets), and it keeps the bounded-state machine that D10's ruling requires (`barriers` + `kTimeoutTicks` + `ar_spin_abort`). A single whole-model megakernel would be 1 packet and would violate D10 outright.

---

## 3. Further structural findings not in the brief

1. **`vegajet plan $MNT/e/models-test/deepseek-v4.1-flash-1214` would fail closed.** `load_ds41_spec` reads HF-rewritten keys — `hidden_size`, `num_hidden_layers`, `moe_intermediate_size`, `sliding_window`, `routed_scaling_factor`, `rms_norm_eps`, `scoring_func`, `kv_source_layer_ids`, `index_source_layer_ids`, `candidate_source_layer_id` (`vm_lower_ds41.cpp:103-139`) — while the shipped `inference/config.json` uses `dim`, `n_layers`, `moe_inter_dim`, `window_size`, `route_scale`, `norm_eps`, `score_func`, `kv_source_layers`, `index_source_layers`, `candidate_source_layer`. `config_num` has no alias table (`safetensors_reader.cpp:355-365`), so `n_layers` = 0 and the guard at `:163` rejects. All 748/803 numbers above are validated against the w16 `real-fixture/config.json`, which is a rewritten copy. **Every plan number in every DS41 report to date rests on a config the checkpoint does not ship.**
2. **TP=3 is not a supported DS41 geometry** (§4b): `8192 % 3 = 2` and `32768 % 3 = 2`, so `Attention.__init__`'s `ColumnParallelLinear`/`RowParallelLinear` asserts fail in the reference; `n_local_groups = 8 // 3 = 2` covers 6 of 8 groups. Either move to TP=2/4 or set `VEGAJET_REPLICATE_MIXER` (`vm_engine.cpp:594-597`) and say so.
3. **MTP router shapes come from the wrong config key.** `vm_lower_ds41.cpp:308-309` validates the MTP router with `S.n_experts` = 384 (backbone) and reads `dspark_num_experts_per_tok` (`:157`), a key **absent** from the shipped config (which has `dspark_n_activated_experts`). The DSpark MoE is 128 routed / top-3 (`model.py:142-149`), so the MTP blocks would pack `vj_router_r6k3` with `top_k = 0`, which `pack_router` refuses (`vm_ds41_dispatch.cpp:44`). Latent — masked by finding 1.
4. **`TokenLaunch` has no `grid_z` field** (`vm_aql.hpp:26-42`); the standalone enqueue passes a literal `1` (`vm_engine.cpp:11916`), so `wo_a`'s `grid_z = cdiv(m, mt)` (`vm_ds41_dispatch.cpp:150`) is silently dropped. Benign only because `olora_tile` refuses `m > 8` and `cdiv(6,8) = 1` — it will bite the first time `M > 8`.
5. **`hc_norm` HcFlat's full re-reduction in every WG** (§4c) is the closest DS41 analogue to Ling's L2 `Norm/HC/Q` bucket, which was 19.0 % of GPU time.
6. **`reduce_argmax_op`'s receive side is the only AR path reading a peer mailbox with a plain, non-`glc` load** (`vj_universal_vm.hip:1350-1353`) rather than `ar_load_rx_u32` (`vj_vm_ar.hpp:46`, `glc slc`). It is covered by the `buffer_wbinvl1_vol` at `:1347`, so no stale window remains — but it is the one site relying on the invalidate instead of load-side `glc`, and the DSpark Markov bias (Trap 5f) will be added right there.

---

## 4. What I verified, and what I did not

**Verified by execution or exact reproduction:**
- 748 backbone launches — reproduced two independent ways (summing `dry_full43.txt:5-47`; simulating every `push()` site in `vm_lower_ds41.cpp:314-500`) and cross-checked against the tag census in `tests/test_vm_lower_ds41.cpp:45-50` (router 43, hc_split 86, hc_pre 86, hc_post 86, wo_a 43, ring_write 43, f32_to_bf16 86, cand_select 1, cand_apply 4).
- w24 vs w28: `vj_vm_ar.hpp`, `vj_vm_bar0_ar_batch.hip`, `vj_universal_vm.hip`, `vegajet_megakernel_vm.hip`, `vj_ds41_hc.hip`, `vj_ds41_cand.hip` are **byte-identical**; `vm_lower_ds41.cpp` differs only by `assign_activation_formats` (+48 lines, no launch change); `kfd_runtime.cpp` only by the `swl10` object pick (+1 line shift, so the ring is `:1331` in w28).
- Fence sites, `pos_patches` call graph, `StepUploads::word` gating, `kernarg_slot >= 2048u`, `aql_wait_space`, `batch_eligible` gating — all read at the cited lines.

**NOT verified, and flagged as such:**
- **No DS41 kernel has ever executed** (w24/REPORT.md:10). Every `ms/tok` figure is a calibrated projection from Ling's measured 10–14.5 µs/launch against DS41's counted launches and its config-derived byte total. Ledger rule #5 forbids presenting it as measured.
- **The `VmEngine::create` refusal in §4(extra)** is read from code (`vm_engine.cpp:2537, 2812-2827, 1828-1836`) and has not been run.
- The `accepted = 0` consequence of Trap 5 is an inference from the missing wiring, not a measurement.
- The w6 DSpark reference (`DSPARK_SPEC.md`) also notes the `mtp.*` checkpoint shards 44–46 were not on disk at its time, so DSpark tensor dtypes come from module constructors. Trap 5's format conclusions inherit that caveat.

**Isolation honoured:** no GPU, no `/dev/kfd`, no `gpuq`, no `rocm-smi`, no `.hsaco` regen. No file under `w24/src`, `w28/src` or `$EXP/src` was modified. `llvm-objdump -d` on pre-existing objects is the only executable step.
