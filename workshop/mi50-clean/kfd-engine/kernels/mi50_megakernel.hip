#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

// ============================================================================
// Bare-Metal AMD gfx906 (Vega 20 / MI50) Tier 2 Megakernel Suite
// Compiled to unbundled ELF .hsaco and dispatched directly via /dev/kfd AQL.
//
// Architectural Invariants:
//  - Wave64 native execution (64 lanes/wavefront)
//  - Decode kernels use explicit glc=1 slc=1 streaming loads (bypassing MI50's 4 MB L2)
//  - Prefill kernels use glc=0 slc=0 cached loads (maximizing L2 tile reuse)
//  - Half-wave cooperative DP4A (lane_id / 32) + __builtin_amdgcn_readfirstlane hoisting
//  - VGPR occupancy budget: <= 32 VGPRs (8 waves/SIMD) or <= 48 VGPRs (5 waves/SIMD)
// ============================================================================

constexpr uint32_t kMaxGpus = 4;
constexpr uint32_t kMailboxMaxElems = 16384;

struct alignas(64) AllReduceMailboxDev {
    volatile uint32_t epoch[kMaxGpus][16];
    uint16_t          payload[kMaxGpus][kMailboxMaxElems];
    uint16_t          reduced[kMailboxMaxElems];
};

// Streaming weight load (decode-only: glc=1 slc=1 bypasses MI50 4 MB L2)
// 2026-11-26: compiler-visible non-temporal loads (gfx9 lowers to glc slc). The previous inline-asm
// versions had no s_waitcnt, so LLVM read/reused the destination VGPRs before the data arrived
// (hbm2_stream_bw_kernel hung after a non-zero fill). The compiler now inserts the vmcnt waits itself.
typedef unsigned int mk_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 load_u32x4_glc_slc(const uint32_t* ptr) {
    mk_u32x4 t = __builtin_nontemporal_load(reinterpret_cast<const mk_u32x4*>(ptr));
    return make_uint4(t.x, t.y, t.z, t.w);
}

__device__ __forceinline__ float load_f32_glc_slc(const float* ptr) {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ void wait_vmcnt0() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}


__device__ __forceinline__ uint32_t load_u32_glc_slc(const volatile uint32_t* ptr) {
    uint32_t v;
    asm volatile(
        "global_load_dword %0, %1, off glc slc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=v"(v)
        : "v"(ptr)
        : "memory");
    return v;
}

__device__ __forceinline__ void store_u32_glc_slc(volatile uint32_t* ptr, uint32_t val) {
    asm volatile(
        "global_store_dword %0, %1, off glc slc\n\t"
        "s_waitcnt vmcnt(0)"
        :
        : "v"(ptr), "v"(val)
        : "memory");
}

// ============================================================================
// Utility: Fast GPU-side copy for KFD staging transfers
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 8)
void kfd_memcpy_u32(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, uint64_t n_u32) {
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u32) {
        dst[idx] = src[idx];
    }
}

// ============================================================================
// Templated Multi-GPU Mailbox AllReduce (FP16) — works over BOTH:
//   - Direct Peer BAR P2P VRAM (PUBLIC | COHERENT | UNCACHED)
//   - Zero-Copy Host-Pinned Coherent Bounce Mailbox (mlock + USERPTR)
// ============================================================================
template <int N_GPUS>
__device__ __forceinline__ void bar_allreduce_fp16(
    AllReduceMailboxDev* __restrict__ mbox,
    float* __restrict__ local_buf,
    uint32_t n_elems,
    uint32_t rank,
    uint32_t epoch_id) {
    const uint32_t tid = threadIdx.x;
    const uint32_t bdim = blockDim.x;

    // 1. Write rank's FP16 partial sums to mailbox payload[rank] (glc slc coherent)
    uint32_t n_pairs = (n_elems + 1u) >> 1;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&mbox->payload[rank][0]);
    for (uint32_t p = tid; p < n_pairs; p += bdim) {
        uint32_t e0 = p * 2u;
        uint32_t e1 = e0 + 1u;
        __half h0 = __float2half(local_buf[e0]);
        __half h1 = (e1 < n_elems) ? __float2half(local_buf[e1]) : __float2half(0.0f);
        uint32_t packed = static_cast<uint32_t>(__half_as_ushort(h0)) |
                          (static_cast<uint32_t>(__half_as_ushort(h1)) << 16);
        store_u32_glc_slc(dst_u32 + p, packed);
    }
    __syncthreads();
    __threadfence_system();

    // 2. Publish rank arrival epoch (one dedicated 64-byte cache line per rank)
    if (tid == 0) {
        store_u32_glc_slc(&mbox->epoch[rank][0], epoch_id);
        // Spin-acquire until all N_GPUS peers reach epoch_id
        #pragma unroll
        for (int r = 0; r < N_GPUS; ++r) {
            if (r != static_cast<int>(rank)) {
                while (load_u32_glc_slc(&mbox->epoch[r][0]) < epoch_id) {
                    asm volatile("s_sleep 1");
                }
            }
        }
    }
    __syncthreads();

    // 3. Reduce across all N_GPUS ranks in FP32, store back to local_buf
    for (uint32_t p = tid; p < n_pairs; p += bdim) {
        float s0 = 0.0f;
        float s1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < N_GPUS; ++r) {
            const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(&mbox->payload[r][0]);
            uint32_t packed = load_u32_glc_slc(src_u32 + p);
            __half h0 = __ushort_as_half(static_cast<uint16_t>(packed & 0xFFFFu));
            __half h1 = __ushort_as_half(static_cast<uint16_t>(packed >> 16));
            s0 += __half2float(h0);
            s1 += __half2float(h1);
        }
        uint32_t e0 = p * 2u;
        uint32_t e1 = e0 + 1u;
        local_buf[e0] = s0;
        if (e1 < n_elems) local_buf[e1] = s1;
    }
    __syncthreads();
}

// ============================================================================
// Persistent Decode Megakernel: Half-Wave Cooperative DP4A GEMV (v_dot4_i32_i8)
// - Each Wave64 splits into 2 half-waves of 32 lanes (half_id = lane_id / 32)
// - Each half-wave cooperatively computes 1 output row across K (b=32 micro-blocks)
// - 4 lanes per kblock (4 x 2 uint32 = 8 uint32 = 32 int8s) -> 8 kblocks/iter per half-wave!
// - __builtin_amdgcn_readfirstlane hoists uniform pointers/strides to SGPRs
// - Streaming glc=1 slc=1 weight loads protect MI50's 4 MB L2 cache
// ============================================================================
template <int N_GPUS>
__device__ __forceinline__ void decode_gemv_dp4a_impl(
    const uint32_t* __restrict__ w_words,   // [rows, num_kblocks, 8]
    const float*    __restrict__ w_scales,  // [rows, num_kblocks]
    const uint32_t* __restrict__ x_words,   // [num_kblocks, 8] (stays L2-cached, glc=0 slc=0)
    const float*    __restrict__ x_scales,  // [num_kblocks]
    float*          __restrict__ y_out,     // [rows]
    AllReduceMailboxDev* __restrict__ mbox, // optional (non-null to perform bar_allreduce_fp16<N>)
    uint32_t rows,
    uint32_t num_kblocks,
    uint32_t rank,
    uint32_t epoch_id,
    uint32_t do_allreduce) {

    const uint32_t lane    = threadIdx.x & 63u;
    const uint32_t wave    = threadIdx.x >> 6;
    const uint32_t half_id = lane >> 5;       // 0 or 1 (half-wave cooperative DP4A)
    const uint32_t sub     = lane & 31u;      // 0..31 within half-wave

    // Hoist uniform parameters to SGPRs via readfirstlane
    const uint32_t rows_s    = __builtin_amdgcn_readfirstlane(rows);
    const uint32_t nk_s      = __builtin_amdgcn_readfirstlane(num_kblocks);
    const uint32_t total_hw  = __builtin_amdgcn_readfirstlane((blockDim.x >> 5) * gridDim.x);
    const uint32_t hw_global = (blockIdx.x * (blockDim.x >> 5)) + (wave * 2u + half_id);

    // Sub-lane decomposition: 16 kblocks per half-wave iteration (2 lanes per kblock, 4 words/lane via dwordx4!)
    const uint32_t kb_lane = sub >> 1;  // 0..15
    const uint32_t w_half  = sub & 1u;  // 0 -> words 0..3, 1 -> words 4..7

    for (uint32_t row = hw_global; row < rows_s; row += total_hw) {
        const uint32_t row_s = row;
        const uint64_t row_kb_base = static_cast<uint64_t>(row_s) * nk_s;
        float acc = 0.0f;

        for (uint32_t kb0 = 0; kb0 < nk_s; kb0 += 16u) {
            const uint32_t kb = kb0 + kb_lane;
            if (kb < nk_s) {
                const uint32_t* wp = w_words + (row_kb_base + kb) * 8ULL + w_half * 4u;
                const uint32_t* xp = x_words + static_cast<uint64_t>(kb) * 8ULL + w_half * 4u;

                // Decode-only streaming weight load (glc=1 slc=1) vs L2-cached activation load
                uint4 wv = load_u32x4_glc_slc(wp);
                float ws = load_f32_glc_slc(w_scales + row_kb_base + kb);
                uint4 xv = *reinterpret_cast<const uint4*>(xp);
                float xs = x_scales[kb];
                wait_vmcnt0();

                int32_t d = 0;
                d = __builtin_amdgcn_sdot4(wv.x, xv.x, d, false);
                d = __builtin_amdgcn_sdot4(wv.y, xv.y, d, false);
                d = __builtin_amdgcn_sdot4(wv.z, xv.z, d, false);
                d = __builtin_amdgcn_sdot4(wv.w, xv.w, d, false);

                acc += static_cast<float>(d) * (ws * xs);
            }
        }

        // Half-wave reduction across 32 lanes (stays strictly within [0..31] or [32..63])
        acc += __shfl_xor(acc, 16, 32);
        acc += __shfl_xor(acc, 8,  32);
        acc += __shfl_xor(acc, 4,  32);
        acc += __shfl_xor(acc, 2,  32);
        acc += __shfl_xor(acc, 1,  32);

        if (sub == 0) {
            y_out[row_s] = acc;
        }
    }

    // Optional fused persistent-block AllReduce (when launched as 1 cooperative block or final stage)
    if (do_allreduce && blockIdx.x == 0 && mbox != nullptr) {
        __syncthreads();
        bar_allreduce_fp16<N_GPUS>(mbox, y_out, rows_s, rank, epoch_id);
    }
}

extern "C" __global__ __launch_bounds__(256, 5)
void decode_gemv_dp4a_persistent_tp2(
    const uint32_t* __restrict__ w_words,
    const float*    __restrict__ w_scales,
    const uint32_t* __restrict__ x_words,
    const float*    __restrict__ x_scales,
    float*          __restrict__ y_out,
    AllReduceMailboxDev* __restrict__ mbox,
    uint32_t rows,
    uint32_t num_kblocks,
    uint32_t rank,
    uint32_t epoch_id,
    uint32_t do_allreduce) {
    decode_gemv_dp4a_impl<2>(w_words, w_scales, x_words, x_scales, y_out, mbox,
                             rows, num_kblocks, rank, epoch_id, do_allreduce);
}

extern "C" __global__ __launch_bounds__(256, 5)
void decode_gemv_dp4a_persistent_tp3(
    const uint32_t* __restrict__ w_words,
    const float*    __restrict__ w_scales,
    const uint32_t* __restrict__ x_words,
    const float*    __restrict__ x_scales,
    float*          __restrict__ y_out,
    AllReduceMailboxDev* __restrict__ mbox,
    uint32_t rows,
    uint32_t num_kblocks,
    uint32_t rank,
    uint32_t epoch_id,
    uint32_t do_allreduce) {
    decode_gemv_dp4a_impl<3>(w_words, w_scales, x_words, x_scales, y_out, mbox,
                             rows, num_kblocks, rank, epoch_id, do_allreduce);
}

// ============================================================================
// Prefill: Shard-Local Wave64 Walsh-Hadamard (size 64) + Native v_dot8_i32_i4
// Uses glc=0 slc=0 cached loads for maximum 4 MB L2 tile reuse across prompt tokens!
// ============================================================================
__device__ __forceinline__ float wave64_fwht64(float v, uint32_t lane) {
    #pragma unroll
    for (uint32_t stride = 1; stride < 64; stride <<= 1) {
        float peer = __shfl_xor(v, stride, 64);
        v = (lane & stride) ? (peer - v) : (v + peer);
    }
    return v * 0.125f; // 1 / sqrt(64)
}

extern "C" __global__ __launch_bounds__(256, 5)
void prefill_hadamard64_quant_int4(
    const float* __restrict__ x_in,       // [M, K] (K multiple of 64)
    uint32_t*    __restrict__ x_q4_words, // [M, K/32, 4]
    float*       __restrict__ x_q4_scales,// [M, K/32]
    uint32_t M,
    uint32_t K) {
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t wave = threadIdx.x >> 6;
    const uint32_t blks_per_row = K >> 6;
    const uint32_t g_wave = blockIdx.x * (blockDim.x >> 6) + wave;
    const uint32_t total_waves = M * blks_per_row;
    if (g_wave >= total_waves) return;

    const uint32_t row = g_wave / blks_per_row;
    const uint32_t blk = g_wave % blks_per_row;
    const float val = wave64_fwht64(x_in[static_cast<uint64_t>(row) * K + blk * 64u + lane], lane);

    // Split Wave64 into two b=32 micro-blocks (half_id 0 and 1) and quantize to signed INT4 [-7, 7]
    const uint32_t sub = lane & 31u;
    const uint32_t half_id = lane >> 5;
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8,  32));
    amax = fmaxf(amax, __shfl_xor(amax, 4,  32));
    amax = fmaxf(amax, __shfl_xor(amax, 2,  32));
    amax = fmaxf(amax, __shfl_xor(amax, 1,  32));

    const float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
    const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    int q = __float2int_rn(val * inv_s);
    q = max(-7, min(7, q));

    // Pack 8 consecutive lanes into one uint32_t via warp shuffles
    uint32_t nib = static_cast<uint32_t>(q & 0xF);
    uint32_t grp_base = sub & ~7u;
    uint32_t packed = 0;
    #pragma unroll
    for (uint32_t n = 0; n < 8; ++n) {
        uint32_t v = __shfl(nib, half_id * 32u + grp_base + n, 64);
        packed |= (v << (n * 4u));
    }

    const uint32_t kb = blk * 2u + half_id;
    const uint32_t nk = K >> 5;
    if ((sub & 7u) == 0u) {
        x_q4_words[(static_cast<uint64_t>(row) * nk + kb) * 4ULL + (sub >> 3)] = packed;
    }
    if (sub == 0u) {
        x_q4_scales[static_cast<uint64_t>(row) * nk + kb] = scale;
    }
}

extern "C" __global__ __launch_bounds__(256, 5)
void prefill_dot8_gemm(
    const uint32_t* __restrict__ w_q4_words,  // [N_out, nk, 4] (glc=0 slc=0 L2 cached!)
    const float*    __restrict__ w_q4_scales, // [N_out, nk]
    const uint32_t* __restrict__ x_q4_words,  // [M, nk, 4]
    const float*    __restrict__ x_q4_scales, // [M, nk]
    float*          __restrict__ y_out,       // [M, N_out]
    uint32_t M,
    uint32_t N_out,
    uint32_t num_kblocks) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x; // output N_out index
    const uint32_t tok = blockIdx.y;                            // prompt token M index
    if (row >= N_out || tok >= M) return;

    float acc = 0.0f;
    const uint64_t w_base = static_cast<uint64_t>(row) * num_kblocks;
    const uint64_t x_base = static_cast<uint64_t>(tok) * num_kblocks;
    for (uint32_t kb = 0; kb < num_kblocks; ++kb) {
        // Normal cached loads (glc=0 slc=0) so weights stay hot in MI50's 4 MB L2 across M tokens
        uint4 wv = reinterpret_cast<const uint4*>(w_q4_words)[w_base + kb];
        uint4 xv = reinterpret_cast<const uint4*>(x_q4_words)[x_base + kb];
        int32_t d = 0;
        d = __builtin_amdgcn_sdot8(wv.x, xv.x, d, false);
        d = __builtin_amdgcn_sdot8(wv.y, xv.y, d, false);
        d = __builtin_amdgcn_sdot8(wv.z, xv.z, d, false);
        d = __builtin_amdgcn_sdot8(wv.w, xv.w, d, false);
        acc += static_cast<float>(d) * (w_q4_scales[w_base + kb] * x_q4_scales[x_base + kb]);
    }
    y_out[static_cast<uint64_t>(tok) * N_out + row] = acc;
}

// ============================================================================
// 6-Slot FP32 Gated DeltaNet (GDN) Ring Buffer Step (O(1) Speculative Rollback)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 8)
void gdn_ring_step_kernel(
    float*       __restrict__ ring_states, // [6, state_elems]
    const float* __restrict__ decay,       // [state_elems]
    const float* __restrict__ update,      // [state_elems]
    uint32_t prev_slot,
    uint32_t next_slot,
    uint32_t state_elems) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < state_elems) {
        float prev = ring_states[static_cast<uint64_t>(prev_slot) * state_elems + idx];
        ring_states[static_cast<uint64_t>(next_slot) * state_elems + idx] =
            prev * decay[idx] + update[idx];
    }
}

// ============================================================================
// EVICT Router-Union Adaptive Prefix Pruning Kernel
// Computes per-expert activation frequency union across candidate token batch
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 8)
void evict_router_union_kernel(
    const uint32_t* __restrict__ token_topk, // [num_tokens * top_k]
    uint32_t*       __restrict__ expert_freq,// [num_experts] (zero-initialized)
    uint32_t total_entries,
    uint32_t num_experts) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_entries) {
        uint32_t e = token_topk[idx];
        if (e < num_experts) {
            atomicAdd(&expert_freq[e], 1u);
        }
    }
}

// ============================================================================
// Sustained HBM2 Read Bandwidth Microbenchmark (glc=1 slc=1, 4x MLP unrolled)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 8)
void hbm2_stream_bw_kernel(
    const uint32_t* __restrict__ src,  // uint4-aligned buffer (e.g., 512 MiB)
    uint32_t*       __restrict__ sink, // [gridDim.x]
    uint64_t n_vec4,
    uint32_t iters) {
    const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t stride4 = stride * 4ULL;
    uint32_t acc = 0;
    for (uint32_t it = 0; it < iters; ++it) {
        uint64_t i = gid;
        for (; i + stride * 3ULL < n_vec4; i += stride4) {
            // compiler-visible non-temporal loads (glc slc on gfx9): the compiler inserts the vmcnt waits itself
            typedef unsigned int nt_u32x4 __attribute__((ext_vector_type(4)));
            const nt_u32x4* s4 = reinterpret_cast<const nt_u32x4*>(src);
            nt_u32x4 v0 = __builtin_nontemporal_load(s4 + i);
            nt_u32x4 v1 = __builtin_nontemporal_load(s4 + i + stride);
            nt_u32x4 v2 = __builtin_nontemporal_load(s4 + i + stride * 2ULL);
            nt_u32x4 v3 = __builtin_nontemporal_load(s4 + i + stride * 3ULL);
            acc ^= v0.x ^ v0.y ^ v0.z ^ v0.w;
            acc ^= v1.x ^ v1.y ^ v1.z ^ v1.w;
            acc ^= v2.x ^ v2.y ^ v2.z ^ v2.w;
            acc ^= v3.x ^ v3.y ^ v3.z ^ v3.w;
        }
        for (; i < n_vec4; i += stride) {
            typedef unsigned int nt_u32x4 __attribute__((ext_vector_type(4)));
            nt_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const nt_u32x4*>(src) + i);
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (acc == 0xdeadbeefu && threadIdx.x == 0) {
        sink[blockIdx.x] = acc;
    }
}

// ============================================================================
// Persistent Multi-GPU Mailbox AllReduce RTT Microbenchmark (TP=2 & TP=3)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 8)
void allreduce_rtt_bench_tp2(
    AllReduceMailboxDev* __restrict__ mbox,
    float* __restrict__ local_buf,
    uint32_t n_elems,
    uint32_t rank,
    uint32_t iters) {
    for (uint32_t e = 1; e <= iters; ++e) {
        bar_allreduce_fp16<2>(mbox, local_buf, n_elems, rank, e);
    }
}

extern "C" __global__ __launch_bounds__(256, 8)
void allreduce_rtt_bench_tp3(
    AllReduceMailboxDev* __restrict__ mbox,
    float* __restrict__ local_buf,
    uint32_t n_elems,
    uint32_t rank,
    uint32_t iters) {
    for (uint32_t e = 1; e <= iters; ++e) {
        bar_allreduce_fp16<3>(mbox, local_buf, n_elems, rank, e);
    }
}
