# Stable 6-Row Routed Expert Kernel Interface (`IFACE-6ROW`)

Status: **FROZEN** (Round 4, experts lane, per `COMMON.md` UPDATE 28u / `PLAN-200.md` Phase 2).
Shared by `experts` (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S), `iq1s` (Q1_0 branch), `astra` (6-row step / prefill), and `flow` (dispatch).

## 1. Design Summary
- **UPDATE 34 default (2026-12-24)**: One-row slots (`m_rows == 1`, one `IqM6Task` per `(tok, expert)` pair, up to `6 * n_tokens <= 36` tasks) dispatched in one `GU_M6S1` launch + one `DOWN_M6` launch (Pass 1 `m_rows == 1` fast path), OR via the existing M1 kernels. Shared tasks (`m_rows >= 2`) remain supported under the **exact same frozen ABI** (`IqM6Task`, `IqGuM6F32Args`, `IqDownM6F32Args`) and should be re-enabled only once card measurements prove a further row costs clearly less than a one-row pass.
- Two separate launches per phase (hot phase, optional cold phase): **GU** (`VJ_IQ_OP=0`, or `VJ_IQ_OP=2` singleton `GU_M6S1`) and **Down+Combine** (`VJ_IQ_OP=1`).
  - Gate and Up always share a format; in 29/40 layers of IQ1_S, Down uses a different format (UPDATE 28v). Keeping GU and Down separate handles arbitrary format pairs with zero cross-product explosion.
- Each unique expert in a phase is described by **one 64-byte `IqM6Task`** (1 cache line), reused verbatim by BOTH GU and Down.
- Each unique expert's weights are read and decoded **once** per superblock and reused across all `m_rows` (`1..6`) tokens that selected it.
- Down fuses weighted combine directly into `y_out[0..n_tokens-1]` with zero `ed_f32` intermediate buffer, zero atomics, zero extra combine launch, and deterministic accumulation in `tasks[0..n_tasks-1]` order.
- Exact FP32 activations (`x_f32`, `ea_f32`, `y_out`). Supports mixed resident (`inter=768`) and cold (`inter=512/768/1024`) shards simultaneously in one launch.

## 2. Symbols, Compile Flags, and Kernarg Sizes

Source file: `ops/kernels/vj_ds41_iq1m_m6_f32.hip`
ABI header:  `ops/kernels/vj_ds41_iq1m_m6_abi.hpp` (`namespace vegajet::ds41_iq1m_abi`)
Compile:     `hipcc --genco --offload-arch=gfx906 -O3 -I<src> -fuse-cuid=none -std=c++17 -DVJ_IQ_TYPE=<T> -DVJ_IQ_OP=<0|1>`

| `VJ_IQ_TYPE` | Format | Suffix | `VJ_IQ_OP=0` (48 B kernargs) | `VJ_IQ_OP=1` (56 B kernargs) | Owner |
|---:|---|---|---|---|---|
| 19 | IQ1_S | `iq1s` | `vj_ds41_iq1m_gu_m6_f32_iq1s` | `vj_ds41_iq1m_down_m6_f32_iq1s` | `experts` |
| 29 | IQ1_M | `iq1m` | `vj_ds41_iq1m_gu_m6_f32_iq1m` | `vj_ds41_iq1m_down_m6_f32_iq1m` | `experts` |
| 16 | IQ2_XXS | `iq2xxs` | `vj_ds41_iq1m_gu_m6_f32_iq2xxs` | `vj_ds41_iq1m_down_m6_f32_iq2xxs` | `experts` |
| 17 | IQ2_XS | `iq2xs` | `vj_ds41_iq1m_gu_m6_f32_iq2xs` | `vj_ds41_iq1m_down_m6_f32_iq2xs` | `experts` |
| 22 | IQ2_S | `iq2s` | `vj_ds41_iq1m_gu_m6_f32_iq2s` | `vj_ds41_iq1m_down_m6_f32_iq2s` | `experts` |
| 41 | Q1_0 | `q1_0` | `vj_ds41_iq1m_gu_m6_f32_q1_0` | `vj_ds41_iq1m_down_m6_f32_q1_0` | `iq1s` |

## 3. Argument Structs (`ops/kernels/vj_ds41_iq1m_m6_abi.hpp`)

```cpp
namespace vegajet::ds41_iq1m_abi {

constexpr uint32_t kM6AbiMagic = 0x49514D36u; // "IQM6"
constexpr uint32_t kM6MaxRows  = 6u;          // max tokens sharing one expert task (and max n_tokens in Down)
constexpr uint32_t kM6MaxTasks = 36u;         // max unique experts per 6-row step (6 tokens * 6 experts)

// 64 bytes (exact cache line), 8-byte aligned. Shared unchanged by GU and Down.
struct alignas(8) IqM6Task {
    uint64_t gate_ptr;    // [ 0] rank-local VA of gate shard [inter, hidden]
    uint64_t up_ptr;      // [ 8] rank-local VA of up shard   [inter, hidden]
    uint64_t down_ptr;    // [16] rank-local VA of down shard [hidden, inter]
    uint32_t inter;       // [24] 512, 768, or 1024 (exact multiple of 256)
    uint16_t m_rows;      // [28] 1..6 active rows sharing this expert
    uint16_t ea_base;     // [30] first intermediate slot; row k uses ea_slot = ea_base + k
    uint8_t  tok_idx[8];  // [32] tok_idx[0..m_rows-1]: token row in x_f32 / y_out (0..n_tokens-1); unused = 0
    float    weight[6];   // [40] router combine weight for row k in [0..m_rows-1] (used by Down)
};
static_assert(sizeof(IqM6Task) == 64);

// 48 bytes, 8-byte aligned.
struct alignas(8) IqGuM6F32Args {
    uint64_t tasks_ptr;       // [ 0] IqM6Task[n_tasks]
    uint64_t x_f32;           // [ 8] float[n_tokens][x_stride_elems] (16-byte aligned base & rows)
    uint64_t ea_out;          // [16] float[total_slots][ea_stride_elems] (16-byte aligned base & rows)
    uint32_t hidden;          // [24] 5120 (exact multiple of 256)
    uint32_t n_tasks;         // [28] 0..36 unique experts in this phase
    uint32_t x_stride_elems;  // [32] >= hidden, multiple of 4 (default 5120)
    uint32_t ea_stride_elems; // [36] >= max_inter, multiple of 4 (default 1024)
    float    clamp;           // [40] SwiGLU clamp (> 0: gate <= clamp, up in [-clamp, clamp]; 0 disables)
    uint32_t abi;             // [44] kM6AbiMagic (0x49514D36u)
};
static_assert(sizeof(IqGuM6F32Args) == 48);

// 56 bytes, 8-byte aligned.
struct alignas(8) IqDownM6F32Args {
    uint64_t tasks_ptr;       // [ 0] IqM6Task[n_tasks] (exact same array as GU)
    uint64_t ea_f32;          // [ 8] float[total_slots][ea_stride_elems] (16-byte aligned base & rows)
    uint64_t y_out;           // [16] float[n_tokens][y_stride_elems] (16-byte aligned base & rows)
    uint32_t hidden;          // [24] 5120 (multiple of 8 typical; any > 0 supported)
    uint32_t n_tasks;         // [28] 0..36 unique experts in this phase
    uint32_t n_tokens;        // [32] 1..6 active output rows in y_out
    uint32_t add_to_out;      // [36] 0 = store y_out[tok][row] = sum; 1 = y_out[tok][row] += sum
    uint32_t ea_stride_elems; // [40] >= max_inter, multiple of 4 (default 1024)
    uint32_t y_stride_elems;  // [44] >= hidden, multiple of 4 (default 5120)
    uint32_t abi;             // [48] kM6AbiMagic (0x49514D36u)
    uint32_t pad0;            // [52] 0
};
static_assert(sizeof(IqDownM6F32Args) == 56);

} // namespace vegajet::ds41_iq1m_abi
```

## 4. Launch Grids (HSA Work-Item Counts, Block = 256)
- **GU**:
  - `block = (256, 1, 1)` (4 waves/WG, 8 intermediate rows/WG = 1 row per half-wave)
  - `grid_x = ((max_inter + 7) / 8) * 256` where `max_inter = max_{i < n_tasks} tasks[i].inter` (96 WGs = 24,576 work-items for resident 768; 128 WGs = 32,768 for cold 1024)
  - `grid_y = n_tasks` (`1..36`)
  - `grid_z = 1`
  - Workgroups with `blockIdx.x * 8 >= tasks[blockIdx.y].inter` return immediately before touching memory.
- **Down**:
  - `block = (256, 1, 1)` (4 waves/WG, 8 hidden rows/WG = 1 row per half-wave)
  - `grid_x = ((hidden + 7) / 8) * 256` (640 WGs = 163,840 work-items for `hidden = 5120`)
  - `grid_y = 1`
  - `grid_z = 1`
  - Stable across future internal tiling (e.g., a 16-row/WG Down variant may accept the same `grid_x` and let excess workgroups exit early, identical to M1 Down).

## 5. Row, Intermediate, and Output Layouts
- **Input `x_f32`**: row-major `float[n_tokens][x_stride_elems]`. Token `tok = task.tok_idx[k]` reads `x_f32 + uint64_t(tok) * x_stride_elems`. Base and stride are multiples of 4 floats (16 B).
  - Note: GU accepts any `tok_idx[k]` in `0..255` (can also serve prefill tiles); Down requires `tok_idx[k] < n_tokens <= 6`.
- **Intermediate `ea_out` / `ea_f32`**: row-major `float[total_slots][ea_stride_elems]`.
  - Host assigns contiguous `ea_base` per task (`task[0].ea_base = 0`, `task[i].ea_base = task[i-1].ea_base + task[i-1].m_rows`).
  - Total slots in a phase `<= 6 * n_tokens <= 36`, fitting inside existing `RankScratch::ea_f32` (`36 * 1024 * 4 = 147,456 B`).
  - Row `k` of `task` writes `ea_out[(task.ea_base + k) * ea_stride_elems + row]` for `row in [0..task.inter)` in GU, and reads the same range in Down.
- **Output `y_out`**: row-major `float[n_tokens][y_stride_elems]`.
  - `add_to_out == 0`: writes `y_out[m * y_stride_elems + row] = sum` for every `m in [0..n_tokens)` (writes `0.0f` for tokens with no experts in this phase).
  - `add_to_out == 1`: adds `y_out[m * y_stride_elems + row] += sum` ONLY for tokens `m` that appeared in at least one task (`active_mask & (1u << m)`), leaving untouched tokens bit-unchanged.
- **Precision & SwiGLU**:
  - Exact FP32 activations, FP32 accumulation per superblock, 32-lane XOR warp reduction.
  - SwiGLU clamp (`a.clamp > 0`): gate clamped from above only (`fminf(c, g)`), up clamped symmetrically (`fminf(c, fmaxf(-c, u))`), matching 1214 (UPDATE 22).
  - For `n_tokens == 1`, output matches M1 (`vj_ds41_iq1m_m1_f32.hip`) bit-for-bit.

## 6. Replaceable Decoder Contract (for `iq1s` Q1_0 Branch)

Inside `ops/kernels/vj_ds41_iq1m_m6_f32.hip`, every format `VJ_IQ_TYPE` provides ONLY these type-specific symbols in the anonymous namespace (the entire GU and Down loop bodies are type-agnostic):

1. `constexpr unsigned kBlkBytes` (bytes per 256-weight superblock: `36` for Q1_0 = two 128-weight blocks; `50/56/66/74/82` for IQ1/IQ2), `constexpr bool kNeedsLut`, and macro names `GU_M6` / `DOWN_M6`.
2. `struct Lut` and `__device__ __forceinline__ void init_lut(Lut& s, unsigned tid)` (for Q1_0: `struct Lut {};`, `constexpr bool kNeedsLut = false;`, and no-op `init_lut`, 0 B LDS; kernel skips `__syncthreads()` when `kNeedsLut == false`).
3. `struct RawBlock` and `__device__ __forceinline__ RawBlock fetch_block(const ScalarStream& p, unsigned t, unsigned row_off, unsigned b)`:
   - Issues VMEM loads for 256-weight superblock `b` (`0 <= b < n`) at row byte offset `row_off` (in bytes: `0` for the even half-wave row, `n * kBlkBytes` for the odd half-wave row). Lane `t in [0..31]` owns weights `[8*t .. 8*t+7]`.
   - `ScalarStream p` is constructed with wave-uniform base and byte extent `rows_in_wave * n * kBlkBytes`, covering the full range `row_off + b * kBlkBytes + kBlkBytes` can reach.
   - `kBlkBytes`, `X8` (`struct alignas(16) X8 { float x[8]; };`), and `ScalarStream::get<N>(lane, block)` / `ScalarStream::get64(lane, block)` match `ops/kernels/vj_ds41_iq1m_m1_f32.hip` (the only `ScalarStream` difference from M1 is `values_at(t, soff)` taking a byte offset `soff` for multi-token activations instead of M1's `values(t, b)`).
4. `struct Decoded8`, `__device__ __forceinline__ Decoded8 decode_block(RawBlock raw, unsigned t, const Lut& lut)`, and `__device__ __forceinline__ float dot_block(const Decoded8& w, const X8& x, float acc)`:
   - `decode_block` runs **once** per unique expert superblock (`sizeof(RawBlock) <= 12` automatically enables software-pipelined `b+1` weight prefetch in GU).
   - `dot_block` runs once per active token row `k in [0..m_rows-1]`, reusing `w`. No specific per-element rounding order `acc + sum(w_j * x_j)` is required: `dot_block` may accumulate the unscaled 8-weight dot product and apply the block scale once per superblock (e.g., `fmaf(w.scale, dot, acc)`, as all five IQ types and Q1_0 `fmaf(d, sum(+-x_j), acc)` do).

For Q1_0 (`VJ_IQ_TYPE == 41`), `iq1s` adds one `#elif VJ_IQ_TYPE == 41` block (`kBlkBytes = 36`, `struct Lut {};`, plus `iq1s/work/m6/q1_0_m6.inc`) with no changes to the GU/Down dispatch loops or ABI.

## 7. Opt-In FP16-Activation Variant (`vj_ds41_iq1m_m6_f16a.hip`, `kM6F16aAbiMagic = 0x49514836u`)

Strictly **opt-in** until coordinator verifies 6,396-token IQ1_S KLD / top-1 / G4 parity; exact FP32 (Sections 1–6) stays the default path.

- **Reuses `IqM6Task` (64 B) verbatim** and uses identical launch grids (`GU`: `((max_inter+7)/8)*256 x n_tasks`; `Down`: `((hidden+7)/8)*256 x 1`, using an internal 16-row/WG paired path when `hidden % 16 == 0`).
- **Symbols**:
  - `vj_ds41_iq1m_cvt_f32_f16_m6` (`IqCvtF32ToF16Args`, 40 B, `VJ_IQ_OP=2`): converts `x_f32[n_tokens][hidden]` -> `x_f16[n_tokens][hidden]` (`v_cvt_pkrtz_f16_f32`, clamped to `±65504`). Grid: `(((cols/2)+255)/256)*256 x n_tokens x 1`.
  - `vj_ds41_iq1m_gu_m6_f16a_<sfx>` (`IqGuM6F16aArgs`, 48 B, `VJ_IQ_OP=0`): single-pass fused Gate+Up across `m_rows=1..6`, reads `_Float16 x_f16`, computes FP32 `v_dot2_f32_f16` + FP32 SwiGLU, writes `_Float16 ea_f16_out` directly (no intermediate conversion launch).
  - `vj_ds41_iq1m_gu_m6s1_f16a_<sfx>` (`IqGuM6F16aArgs`, 48 B, `VJ_IQ_OP=3`): optional low-VGPR singleton (`m_rows == 1`) GU for UPDATE 31 mixed launch; reuses `IqGuM6F16aArgs` & `IqM6Task` verbatim (no-op on `m_rows != 1`).
  - `vj_ds41_iq1m_down_m6_f16a_<sfx>` (`IqDownM6F16aArgs`, 56 B, `VJ_IQ_OP=1`): 16-row/WG paired fused Down+Combine, reads `_Float16 ea_f16`, outputs exact FP32 `y_out`.
- **Replaceable Q1_0 Decoder Contract (`VJ_IQ_TYPE == 41`)**:
  - Same `kBlkBytes = 36`, `kNeedsLut = false`, `struct Lut {};`, `RawBlock`, `fetch_block`.
  - `struct Decoded8F16 { uint32_t p[4]; float scale; };` where `Q1_0` packs `±1.0` into 4 `f16x2` pairs (`0x3c00` / `0xbc00`, exact in FP16) + `scale = float(d)`, and `dot_block_f16` runs 4× `dot2_f16_pair(w.p[j], x.p[j], dot)` + `fmaf(w.scale, dot, acc)`.

## 8. Optional Mixed-Launch Singleton GU (`UPDATE 31`)

For dispatchers that partition unique experts into shared (`m_rows >= 2`, sorted descending by `m_rows` for zero tail idle) and singletons (`m_rows == 1`, ~65% of unique experts):
- Exact FP32: `vj_ds41_iq1m_gu_m6s1_f32_<sfx>` (`VJ_IQ_OP=2`, `IqGuM6F32Args`, 48 B, `30–33 VGPR` / 7–8 waves/SIMD).
- Opt-in FP16-act: `vj_ds41_iq1m_gu_m6s1_f16a_<sfx>` (`VJ_IQ_OP=3`, `IqGuM6F16aArgs`, 48 B, `<=28 VGPR` / 8–9 waves/SIMD).
- Both reuse `IqM6Task` and the standard GU grid (`((max_inter+7)/8)*256 x n_singletons x 1`) verbatim, require zero ABI changes, and safely skip any task with `m_rows != 1`. `Q1_0` (`VJ_IQ_TYPE == 41`) compiles both symbols automatically via Section 6/7 decoder hooks.
