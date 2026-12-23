// SPDX-License-Identifier: AGPL-3.0-only
// Host contract of the large-M prefill kernel suite.
//
// Three gate-passed code objects, wired behind one environment lever so an M = 1 decode is untouched:
//
//   VJ_FAST_PREFILL=1     vj_prefill_gemm_q8.hsaco      tiled Q8_0 x Q8_1 GEMM, M = 8..128   (dense projections)
//                         vj_mla_flash_prefill.hsaco    tiled causal Flash-MLA,  M = 8..128   (absorbed attention)
//                         vj_vm_moe_iq_grouped.hsaco    CSR-bucketed IQ2 MoE,   M = 4..128   (routed experts)
//
// VJ_BAR0_AR_BATCH is deliberately NOT part of this module: the live batched AllReduce (vj_vm_bar0_ar_batch,
// core/vm_engine.cpp bar0_ar_batch_env / RankState::batch_arb_va) already owns that lever with the M = 1
// wire protocol and the uniform receive-bank pitch this suite cannot reproduce (a second implementation would
// shadow a measured path). This header's Launch machinery serves that kernel's loader entry only.
//
// Everything here is host side and allocation free on the hot path: a caller builds a descriptor, hands it a device
// VA, and gets a `Launch` back. The two invariants the code objects were gated on are enforced in one place
// (`finish_launch`), not at every call site:
//
//   * grid_x is a WORKITEM count: grid_x = workgroups_x * wg_x. The AQL packet publishes
//     `gridDim.x = grid_size_x / block_size_x` (core/kfd_runtime.cpp), so a dispatch that forgot the `* wg_x` would
//     launch a fraction of the grid and the kernels' own `m_tiles != gridDim.x` guard would refuse it.
//   * kernarg_bytes is exactly 24 == the offset of `hidden_block_count_x` in every one of these code objects
//     (verified with `llvm-readelf --notes` in each genesis-v2 gate run). Passing 32 or 280 shifts the implicit args
//     and the kernel reads `gridDim.x == 0`.
//
// Every descriptor below is the shipped ABI byte for byte (the static_asserts are the ones the gate directories
// carry), so a code object rebuilt from its own source keeps working against this header.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::fpsuite {

// ---- shared launch ABI ----------------------------------------------------------------------------------------
// {desc, u32, u32, status}: exactly 24 B, so hidden_block_count_x sits at +24. The two u32 words are named after the
// kernels that read them: `m` is M (tokens) everywhere except the Q8 GEMM, whose kernarg is {desc, m_tiles, flags,
// status} -- m_tiles is the token-tile count the kernel compares against gridDim.x. `pos0` is the position of token 0
// for the MLA kernel and a reserved 0 for the rest.
struct alignas(8) Args {
    uint64_t desc = 0;   // this launch's descriptor (device VA)
    uint32_t m = 0;      // M, or (Q8 GEMM) m_tiles == gridDim.x
    uint32_t pos0 = 0;   // MLA: position of token 0; others: 0
    uint64_t status = 0; // IoBlock::status (bit 0 = the launch was refused)
};
static_assert(sizeof(Args) == 24 && offsetof(Args, status) == 16, "24 B kernarg ABI: hidden args at +24");
constexpr uint32_t kKernargBytes = 24u;

// ---- vj_prefill_gemm_q8 ---------------------------------------------------------------------------------------
// Q8_0 symmetric weights (codes + one scale per 32-block) x Q8_1 activations (codes + one f32 scale per 32-block).
struct alignas(16) Q8Desc {
    uint64_t w_qs = 0, w_ds = 0, x_qs = 0, x_ds = 0, y = 0; // plane base addresses
    uint32_t N = 0, K = 0, M = 0;                          // output rows, reduction length, tokens
    uint32_t w_ld = 0, x_ld = 0;                           // codes row stride, bytes
    uint32_t wds_ld = 0, wds_bstep = 2;                    // weight scale row stride (B), block step (B)
    uint32_t xds_ld = 0, xds_bstep = 4;                    // activation scale row stride (B), block step (B)
    uint32_t y_ld = 0;                                     // output row stride, floats
    uint32_t flags = 0;
    uint32_t reserved[3] = {};
};
static_assert(sizeof(Q8Desc) == 96 && offsetof(Q8Desc, flags) == 80, "q8 prefill gemm descriptor ABI");
enum : uint32_t { kQ8FlagWScaleBf16 = 1u << 0 }; // weight scale plane is bf16 (else f16)
enum : uint32_t { kQ8BN = 64u, kQ8BK = 64u };    // weight rows / reduction elements per workgroup tile
enum class Q8Variant : uint32_t {
    kSingleScale = 0, // one f32 per 32-block (VegaJet Q8_1: `xd[m * nb + b]`, what the VM's producers write)
    kHalfScale = 1,   // two f32 per 32-block (VegaJet "Q8_1_16", cols == 2560 only)
};
// Fill the descriptor for a plain f32 per-32-block activation scale plane and f16 weight scales -- the layout the
// VM's QuantizeF32 / RmsF32 / ActMulQ8 producers emit and vj_vm_gemm_q8_kernel consumes.
Q8Desc make_q8_desc(const void* w_qs, const void* w_ds, const void* x_qs, const void* x_ds, void* y, uint32_t N,
                    uint32_t K, uint32_t M, uint32_t w_ld = 0, uint32_t x_ld = 0, uint32_t y_ld = 0,
                    bool wscale_bf16 = false, bool xscale_pair = false);

// ---- vj_mla_flash_prefill -------------------------------------------------------------------------------------
// Absorbed causal MLA: kBM = 8 queries of one head per workgroup; d_kv / d_rope are the kernel's compile-time tiles.
struct alignas(16) MlaDesc {
    uint64_t q_lat = 0;  // [tokens][heads][512] f16, head stride 1024 B
    uint64_t q_rot = 0;  // [tokens][heads][64]  f16, head stride 128 B
    uint64_t k_lat = 0;  // [kv][512] f16
    uint64_t k_rot = 0;  // [kv][64]  f16
    uint64_t out_q8 = 0; // [tokens][heads][512] i8,  head stride 512 B
    uint64_t out_sc = 0; // [tokens][heads][16]  f32, head stride 64 B
    uint64_t gate = 0;   // [tokens][heads][512] f32 (0 = no gate), head stride 2048 B
    uint64_t sinks = 0;  // [heads] f32 (0 = none)
    uint32_t heads = 0, window = 0, k_n = 0;
    uint32_t q_st = 0, qr_st = 0, k_st = 0, kr_st = 0;
    uint32_t oq_st = 0, osc_st = 0, gate_st = 0;
    uint32_t d_kv = 0, d_rope = 0; // must be 512 / 64: another geometry is a recompile
    float scale = 0.0f;
    uint32_t reserved[3] = {};
};
static_assert(sizeof(MlaDesc) == 128 && offsetof(MlaDesc, scale) == 112, "FlashMlaDesc ABI");
enum : uint32_t { kMlaQueries = 8u, kMlaThreads = 256u, kMlaDKv = 512u, kMlaDRope = 64u, kMlaBlocks = 16u };

// ---- vj_vm_moe_iq_grouped -------------------------------------------------------------------------------------
// Token-bucketed routed experts: IQ2_XXS gate+up and IQ2_S down decoded once per tile of up to `tile` selections.
struct alignas(16) GroupedMoeDesc {
    uint64_t g_scale = 0, g_sign = 0, g_index = 0; // IQ2_XXS gate planes (expert 0 slab)
    uint64_t u_scale = 0, u_sign = 0, u_index = 0; // IQ2_XXS up planes
    uint64_t d_scale = 0, d_sign = 0, d_index = 0; // IQ2_S down planes
    uint64_t x = 0, ea = 0, ed = 0, out = 0;       // activations / outputs (f32)
    uint64_t xq = 0, xs = 0, eq = 0, es = 0;       // int8 scratch filled by the launch itself
    uint64_t expert_ids = 0, token_off = 0, token_idx = 0, token_wts = 0, slot_of = 0, tile_meta = 0;
    uint64_t sync = 0;                             // u32[4] counters (zeroed before the launch, self-resetting)
    uint32_t g_ss = 0, g_gs = 0, g_is = 0;
    uint32_t u_ss = 0, u_gs = 0, u_is = 0;
    uint32_t d_ss = 0, d_gs = 0, d_is = 0;
    uint32_t x_st = 0, ea_st = 0, ed_st = 0, out_st = 0;
    uint32_t cols = 0, rows = 0, drows = 0, k = 0;
    uint32_t experts = 0, nb = 0, ntiles = 0, tile = 0;
    uint32_t aflags = 0;
    float aeps = 0.0f;
};
static_assert(sizeof(GroupedMoeDesc) % 16 == 0, "GroupedMoeDesc ABI: 16 B multiples");
static_assert(offsetof(GroupedMoeDesc, x) == 9 * 8, "GroupedMoeDesc x offset");
struct alignas(8) GroupedArgs {
    uint64_t desc = 0;
    uint32_t M = 0;
    uint32_t pos0 = 0; // reserved: prefill ignores the position
    uint64_t status = 0;
};
static_assert(sizeof(GroupedArgs) == 24u && offsetof(GroupedArgs, status) == 16u, "24 B kernarg ABI");
enum : uint32_t { kMoeTile4 = 4u, kMoeTile8 = 8u, kMoeTile16 = 16u };
enum : uint32_t { kMoeThreads = 256u, kMoeMaxExperts = 1024u, kMoeMaxSel = 128u * 32u };
// Activation clamp flag of the IQ2 gate/up epilogue (vm::SwigluClamp / vm::GeGluActivation in vj_vm_desc.hpp).
enum : uint32_t { kMoeSwigluClamp = 1u << 19, kMoeGeGlu = 1u << 4 };

// Rows one workgroup unit covers, and the workgroups per CU the kernel is compiled for.
inline uint32_t moe_rows_per_unit(uint32_t tile) { return tile == kMoeTile16 ? 8u : (tile == kMoeTile8 ? 16u : 32u); }
inline uint32_t moe_wgs_per_cu(uint32_t tile) { return tile == kMoeTile16 ? 3u : 4u; }
inline uint32_t moe_lds_bytes(uint32_t tile) { return 10240u + 2u * tile * 72u * 4u; }
inline uint32_t moe_rowgroups(uint32_t rows, uint32_t tile) {
    const uint32_t rpu = moe_rows_per_unit(tile);
    return (rows + rpu - 1u) / rpu;
}
// The shape contract every one of the six exports, the host builder and the CPU model share.
bool moe_shape_ok(uint32_t M, uint32_t tile, uint32_t cols, uint32_t rows, uint32_t drows, uint32_t k, uint32_t experts,
                  uint32_t nb, uint32_t ntiles);
const char* moe_gu_symbol(uint32_t tile);
const char* moe_dn_symbol(uint32_t tile);

// CSR work list. The kernel relies on this order: buckets ascend by expert id, selections inside a bucket keep
// token-major order, each bucket is cut into tiles of `tile` selections with only the last one short, and
// slot_of[m * top_k + j] is the CSR index of selection (m, j).
struct Route {
    const uint32_t* ids = nullptr; // [M * top_k]
    const float* wts = nullptr;    // [M * top_k]
    uint32_t M = 0, top_k = 0, n_experts = 0;
};
struct Csr {
    uint32_t tile = kMoeTile16;
    uint32_t nb = 0, total = 0, ntiles = 0, max_bucket = 0, min_nonzero = 0;
    std::vector<uint32_t> expert_ids, token_off, token_idx, slot_of, tile_meta, count, cursor;
    std::vector<float> token_wts;
    void reserve(uint32_t n_experts, uint32_t max_sel);
    // Total bytes of the six device arrays a launch needs (u32/u32/u32/f32/u32/u32 prefixes).
    size_t device_bytes() const {
        return size_t(nb) * 4u + (size_t(nb) + 1u) * 4u + size_t(total) * 4u + size_t(total) * 4u + size_t(total) * 4u +
               size_t(ntiles) * 16u;
    }
};
// Returns false on a malformed input (id >= n_experts, non-finite weight, M / top_k / tile out of range).
bool moe_build_csr(const Route& in, uint32_t tile, Csr& out);
// The widest of 4 / 8 / 16 whose mean bucket fill (total / nb) is at least half the tile.
uint32_t moe_best_tile(uint32_t total, uint32_t nb);
bool moe_retile(Csr& out);
// Pre-build estimate for a routing whose `nb` is not known yet.
uint32_t moe_pick_tile(uint32_t M, uint32_t top_k, uint32_t n_experts);
// Writes the six CSR pointers of `d` and the {nb, ntiles, tile} fields.
void moe_fill_csr(GroupedMoeDesc& d, const Csr& c);
// workgroups of one stage: min(units, 60 CUs x wgs_per_cu), 0 when the shape has no work.
uint32_t moe_stage_wgs(const GroupedMoeDesc& d);

// ---- launch record --------------------------------------------------------------------------------------------
// The only way to turn a descriptor into a dispatch: it computes grid_x from the workgroup count and pins
// kernarg_bytes to 24, so no call site can get either wrong.
struct Launch {
    const char* symbol = nullptr;
    uint32_t wgs_x = 0, wgs_y = 1, wgs_z = 1; // workgroups
    uint32_t wg_x = 0, wg_y = 1, wg_z = 1;    // threads per workgroup
    uint32_t kernarg_bytes = kKernargBytes;
    Args args{};
    uint32_t grid_x() const { return wgs_x * wg_x; } // workitems, never workgroups
};
// Validates the two invariants above plus a non-empty grid; returns false with a reason in *why.
bool finish_launch(Launch* l, std::string* why);

// ---- feature levers -------------------------------------------------------------------------------------------
bool fast_prefill();      // VJ_FAST_PREFILL=1
// True when the lever is set AND the code object's kernels resolved (the caller clears this when it does not).
void note_symbol_missing(const char* symbol);

// ---- builders: descriptor + device VA in, Launch out -----------------------------------------------------------
bool make_q8_launch(const Q8Desc& d, uint64_t desc_va, uint64_t status_va, Launch* out, std::string* why);
bool make_mla_launch(const MlaDesc& d, uint64_t desc_va, uint64_t status_va, uint32_t M, uint32_t pos0, Launch* out,
                     std::string* why);
bool make_moe_launches(const GroupedMoeDesc& d, uint64_t desc_va, uint64_t status_va, uint32_t M, Launch* gu,
                       Launch* dn, std::string* why);

} // namespace vegajet::fpsuite
