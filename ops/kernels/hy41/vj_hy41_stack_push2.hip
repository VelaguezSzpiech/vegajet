// SPDX-License-Identifier: AGPL-3.0-only
// Streaming 3-row cell push + gate in one 192-thread (3-wave, exact nb=12, <=40 VGPR 6-wave occupancy) Q8 grid.
// Group 0 (split only): peer receiver with s_sleep backoff.
// Compute groups 0..cgroups-1: load x once into registers, stream-push 3-row stack cells directly from LDS
// to both peers + local output (parallel 3-thread reduction), then compute gate rows with q8_row1-style
// pipelined put(sum16(prev)) and single Phase-2 barrier (32-row LDS buffer). Bit-exact to q8_row1_nb12.
#include "ops/kernels/hy41/vj_hy41_q8_role.hiph"
#ifdef HY41_EMU
#define GP(T, v) reinterpret_cast<T*>(v)
using U4 = uint4;
#else
#include "ops/kernels/vj_global_ptr.hiph"
#define GP(T, v) VJ_GLOBAL_PTR(T, v)
typedef uint32_t U4 __attribute__((ext_vector_type(4)));
#endif
#include "ops/kernels/hy41/vj_hy41_gather_one.hiph"

using namespace vegajet::hy41;

namespace {
__device__ __forceinline__ q8role::Block fetch_off(simd::G<const uint8_t> base, uint32_t qo, uint32_t so) {
    q8role::Block r;
    __builtin_memcpy(r.q, base + qo, 16);
    __builtin_memcpy(&r.scale, base + so, 2);
    return r;
}
__device__ __forceinline__ uint32_t fresh_tid() {
    uint32_t t = threadIdx.x;
#ifndef HY41_EMU
    asm("" : "+v"(t));
#endif
    return t;
}
}  // namespace

extern "C" __global__ __launch_bounds__(192, 1) __attribute__((amdgpu_num_vgpr(40))) void vj_hy41_stack_push2(const SynthStackPush2KA a) {
    if (!a.replicated && blockIdx.x == 0u) {
        gather_one<kSynthStack, 192u, true>(a.g);
        return;
    }
    __shared__ float scratch[34u * 12u];  // 32 rows + dummy slot 0 + spare (1632 B)
    const unsigned g = blockIdx.x - (a.replicated ? 0u : 1u);
    constexpr unsigned nb = 12u;
    const unsigned stride = dense_unit_bytes(nb, kFmtQ8);

    float xreg[16];
    {
        const unsigned t0 = threadIdx.x, b0 = t0 >> 4, l0 = t0 & 15u;
#pragma unroll
        for (unsigned j = 0u; j < 4u; ++j)
            q8role::load_x4(xreg + 4u * j, simd::gp<const float>(a.x) + 256u * b0 + dense_x_chunk(l0, j, kFmtQ8));
    }

    // Phase 1: stream stack rows in 3-row cells, pushing each completed cell immediately to peers.
    const unsigned total_cells = (a.stack_rows + 2u) / 3u;
    const unsigned me = a.g.ex.card;
#pragma nounroll
    for (unsigned c = g; c < total_cells; c += a.cgroups) {
        const unsigned t = fresh_tid(), b = t >> 4, l = t & 15u;
        const unsigned r0 = 3u * c;
        const unsigned nr = (a.stack_rows - r0 < 3u) ? (a.stack_rows - r0) : 3u;
        const auto wbase = simd::gp<const uint8_t>(a.stack + uint64_t(r0) * stride);
        uint32_t qo = q8_off(b, l), so = q8_scale_off(nb, b, l);
        unsigned left = nr - 1u;
        q8role::Block cur = fetch_off(wbase, qo, so);
        if (left) { qo += stride; so += stride; --left; }
        __builtin_amdgcn_sched_barrier(0);
        unsigned slot = b;
        float prev = 0.f;
#pragma nounroll
        for (unsigned j = 0u; j < nr; ++j) {
            q8role::Block nxt = fetch_off(wbase, qo, so);
            if (left) { qo += stride; so += stride; --left; }
            __builtin_amdgcn_sched_barrier(0);
            float v = 0.f;
#pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) v = simd::dot4(cur.q[k], xreg + 4u * k, v);
            v = simd::q8_scaled_dot(v, cur.scale);
            const float sp = simd::sum16(prev);
            if (l == 15u) scratch[slot] = sp;
            slot += nb;
            prev = v;
            cur = nxt;
        }
        {
            const float sp = simd::sum16(prev);
            if (l == 15u) scratch[slot] = sp;
        }
        __syncthreads();

        // Parallel 3-thread reduction in wave 0 + peer cell push via wave XOR shuffle.
        if (t < 64u) {
            uint32_t my_bits = 0u;
            if (t < nr) {
                float sum = 0.f;
#pragma unroll
                for (unsigned k = 0u; k < nb; ++k) sum += scratch[(t + 1u) * nb + k];
                my_bits = simd::bits(sum);
                if (a.replicated) {
                    unsigned row = r0 + t, seg = 0u;
                    if (row >= kStackIk) { seg = 2u; row -= kStackIk; }
                    else if (row >= kStackKv) { seg = 1u; row -= kStackKv; }
                    GP(uint32_t, a.g.y[seg])[row] = my_bits;
                } else {
                    unpack_one<kSynthStack>(a.g, me, r0 + t, my_bits);
                }
            }
            if (!a.replicated) {
                const uint32_t b1 = __shfl_xor(my_bits, 1u, 64);
                const uint32_t b2 = __shfl_xor(my_bits, 2u, 64);
                if (t == 0u) {
                    U4 cell;
                    cell.x = my_bits; cell.y = b1; cell.z = b2;
                    cell.w = cell_check(cell.x, cell.y, cell.z, a.g.ex.tag);
#pragma unroll
                    for (unsigned p = 0u; p < 3u; ++p) if (p != me) {
                        const uint64_t dst = a.g.ex.tx[p] + 16ull * c;
#ifdef HY41_EMU
                        *GP(U4, dst) = cell;
#else
                        asm volatile("global_store_dwordx4 %0, %1, off glc slc" : : "v"(dst), "v"(cell) : "memory");
#endif
                    }
                }
            }
        }
        __syncthreads();
    }

    // Phase 2: gate rows with q8_row1-style pipelined put(sum16(prev)) and single barrier (up to 32 rows/WG).
    const unsigned q = a.gate_rows / a.cgroups, rem = a.gate_rows % a.cgroups;
    const unsigned r_begin = g * q + (g < rem ? g : rem);
    const unsigned r_cnt = q + (g < rem ? 1u : 0u);
    if (r_cnt == 0u) return;

    for (unsigned off = 0u; off < r_cnt; off += 32u) {
        const unsigned t = fresh_tid(), b = t >> 4, l = t & 15u;
        const unsigned bn = (r_cnt - off < 32u) ? (r_cnt - off) : 32u;
        const auto wbase = simd::gp<const uint8_t>(a.gate + uint64_t(r_begin + off) * stride);
        uint32_t qo = q8_off(b, l), so = q8_scale_off(nb, b, l);
        unsigned left = bn - 1u;
        q8role::Block cur = fetch_off(wbase, qo, so);
        if (left) { qo += stride; so += stride; --left; }
        __builtin_amdgcn_sched_barrier(0);
        unsigned slot = b;
        float prev = 0.f;
#pragma nounroll
        for (unsigned j = 0u; j < bn; ++j) {
            q8role::Block nxt = fetch_off(wbase, qo, so);
            if (left) { qo += stride; so += stride; --left; }
            __builtin_amdgcn_sched_barrier(0);
            float v = 0.f;
#pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) v = simd::dot4(cur.q[k], xreg + 4u * k, v);
            v = simd::q8_scaled_dot(v, cur.scale);
            const float sp = simd::sum16(prev);
            if (l == 15u) scratch[slot] = sp;
            slot += nb;
            prev = v;
            cur = nxt;
        }
        {
            const float sp = simd::sum16(prev);
            if (l == 15u) scratch[slot] = sp;
        }
        __syncthreads();
        if (t < bn) {
            float sum = 0.f;
#pragma unroll
            for (unsigned k = 0u; k < nb; ++k) sum += scratch[(t + 1u) * nb + k];
            simd::gp<float>(a.out)[r_begin + off + t] = sum;
        }
        if (off + 32u < r_cnt) __syncthreads();
    }
}
