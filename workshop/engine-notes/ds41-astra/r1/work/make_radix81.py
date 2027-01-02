from pathlib import Path
s=Path('src/ops/kernels/vj_ds41_iq1m_gu_row1_f32.hip').read_text()
s='// EXPERIMENT: 64-byte IQ1_S radix81 layout; not integrated into runtime.\n'+s
s=s.replace('constexpr unsigned kBlkBytes = 50u;', 'constexpr unsigned kBlkBytes = 64u;')
s=s.replace('uint32_t goff[2048];                // 8,192 B -> 8,848 B', '// No dependent grid-offset table in this layout.')
a=s.index('    __builtin_memcpy(dst + tid * 16u, src + tid * 16u, 16);',s.index('struct alignas(16) Row1Lds {\n    Half4'))
b=s.index('\n__device__ __forceinline__ Half4 read_h4',a)
s=s[:a]+'''    if (tid < 41u) __builtin_memcpy(dst + tid * 16u, src + tid * 16u, 16);
}
''' + s[b:]
a=s.index('struct WStream {');b=s.index('\n__device__ __forceinline__ float finish_dot16',a)
s=s[:a]+'''// Layout: d[2], eight scale/delta nibbles[4], 64 radix81 fields[56], padding[2].
// q offset is 6 + floor(28*lane/8); header offset is 2 + floor(lane/4).
struct WStream {
#if defined(VJ_IQ_CPU_CHECK) || defined(VJ_DENSE_HOST_CHECK)
    const uint8_t* ptr;
    unsigned size;
    WStream(uint64_t a, unsigned bytes) : ptr(reinterpret_cast<const uint8_t*>(a)), size(bytes) {}
    Raw16 load(unsigned vd, unsigned vq, unsigned vh, unsigned soff) const {
        if (soff + vq + 4u > size) return {0u, 0u, 0u};
        uint16_t d; uint32_t q;
        __builtin_memcpy(&d, ptr + soff + vd, 2);
        __builtin_memcpy(&q, ptr + soff + vq, 4);
        return {d, q, uint32_t(ptr[soff + vh])};
    }
#else
    __amdgpu_buffer_rsrc_t r;
    __device__ __forceinline__ WStream(uint64_t a, unsigned bytes)
        : r(__builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(a), 0, bytes, kTritDescriptor)) {}
    __device__ __forceinline__ Raw16 load(unsigned vd, unsigned vq, unsigned vh, unsigned soff) const {
        const uint32_t d = __builtin_amdgcn_raw_buffer_load_b16(r, vd, soff, VJ_ROW1_CACHE);
        const uint32_t q = __builtin_amdgcn_raw_buffer_load_b32(r, vq, soff, VJ_ROW1_CACHE);
        const uint32_t h = __builtin_amdgcn_raw_buffer_load_b8(r, vh, soff, VJ_ROW1_CACHE);
        return {d, q, h};
    }
#endif
};
''' + s[b:]
a=s.index('    const uint32_t h6 = r.h >> shift0;');b=s.index('    __builtin_amdgcn_sched_barrier(0);',s.index('    const uint32_t g1 = read_goff',a))
s=s[:a]+'''    // shift0 is the lane; two neighbouring lanes share one parameter nibble.
    const unsigned lane = shift0;
    const unsigned h = ((r.h >> (4u * ((lane >> 1u) & 1u))) & 15u) << 12u;
    const unsigned q = r.q01 >> (4u * (lane & 1u));
    const uint32_t g0 = ((q & 127u) << 3u) | (((q >> 7u) & 127u) << 19u);
    const uint32_t g1 = (((q >> 14u) & 127u) << 3u) | (((q >> 21u) & 127u) << 19u);
''' + s[b:]
a=s.index('__device__ __forceinline__ float eval_one16(');b=s.index('\n#else // ============================== IQ2_XS',a)
t=s[a:b].replace('init_delta_sx(r.h, sx8)','init_delta_sx(h, sx8)').replace('finish_dot16(r.d, r.h, dh, dl)','finish_dot16(r.d, h, dh, dl)').replace('\n#endif\n}', '\n}')
s=s[:a]+t+s[b:]
s=s.replace('const unsigned voff_d = (blk << 5) + (blk << 4) + (blk << 1); // blk * 50\n    const unsigned voff_q = voff_d + 2u + 2u * l;\n    const unsigned voff_h = voff_d + 34u + 2u * (l >> 1);\n    const unsigned shift0 = 6u * (l & 1u);', 'const unsigned voff_d = blk << 6;\n    const unsigned voff_q = voff_d + 6u + ((28u * l) >> 3u);\n    const unsigned voff_h = voff_d + 2u + (l >> 2u);\n    const unsigned shift0 = l;')
s=s.replace('vj_ds41_iq1m_gu_row1_m6_f32_iq1s','vj_ds41_iq1m_gu_radix81_m6_f32_iq1s')
Path('work/radix81.hip').write_text(s)
