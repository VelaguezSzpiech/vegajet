// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/q4/q4_dev.hiph"
#include "ops/kernels/q4/q4_abi_draft.hpp"
using namespace vegajet::q4;

// IQ4_NL as in decode_row_iq4_nl. No addition of zero: scales of either
// sign, including -0, must give exactly the host embedding's bit pattern.
__device__ __forceinline__ float draft_level(uint32_t code) {
#ifndef Q4_EMU
    asm("" : "+v"(code));
#endif
    const uint32_t word = code < 8 ? (code < 4 ? 0xbfad9881u : 0xf6eaddcfu)
                                   : (code < 12 ? 0x26190d01u : 0x71594535u);
    return float(int8_t(word >> (8u*(code&3u))));
}

// Every card reads the same pinned header and payload. The following
// row_gather launch waits for the entire grid before using the row indices.
extern "C" __global__ __launch_bounds__(256) void vj_q4_draft_upload(const DraftUploadKA a) {
    const uint32_t t = threadIdx.x, b = blockIdx.x, m = blockIdx.y;
    if (m >= a.M) return;
    const auto* src = VJ_GLOBAL_PTR(const uint8_t,a.host);
    float* out = VJ_GLOBAL_PTR(float,a.embedding) + m*kD;
    if (!m && !b && t < a.M) {
        const auto meta = make_srd(src,kDraftHeader);
        VJ_GLOBAL_PTR(uint32_t,a.ids)[t] = buf_ld<uint32_t,3>(meta,t*4u);
        VJ_GLOBAL_PTR(uint32_t,a.positions)[t] = buf_ld<uint32_t,3>(meta,(kDraftSlots+t)*4u);
        VJ_GLOBAL_PTR(uint32_t,a.rows)[t] = buf_ld<uint32_t,3>(meta,(2u*kDraftSlots+t)*4u);
    }
    // 256 lanes unpack 16 blocks of 32 values. Stage each input byte just
    // once instead of fetching the scales and packed nibbles separately.
    __shared__ uint4 buf[18];
    const auto row = make_srd(src+kDraftHeader+m*kDraftIQBytes,kDraftIQBytes);
    if (t < 18) buf[t] = buf_ld<uint4,3>(row,(b*18u+t)*16u);
    __syncthreads();
    const auto* bytes = reinterpret_cast<const uint8_t*>(buf);
    const uint32_t group = t>>4, lane = t&15u, i = group*18u;
    const float d = f16_bits_to_f32(uint16_t(bytes[i] | uint32_t(bytes[i+1])<<8));
    const uint32_t q = bytes[i+2u+lane], j = b*512u+group*32u+lane;
    out[j] = d*draft_level(q&15u);
    out[j+16] = d*draft_level(q>>4);
}
