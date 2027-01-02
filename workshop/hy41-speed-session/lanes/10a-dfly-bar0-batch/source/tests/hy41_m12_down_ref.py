#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Emit a CPU translation of the original @downrt, which lacks HY41_EMU.
Only replace device interfaces, asm and the SGPR file. In particular keep its
prefetch, decoder, task order, four specializations and both reductions.
"""
from pathlib import Path
import re

src = Path(__file__).resolve().parents[1] / 'ops/kernels/vj_hy41_down_rt.hip'
s = src.read_text()
s = s.replace(' __attribute__((address_space(4)))', '')
s = s.replace('__builtin_amdgcn_readfirstlane(v)', 'uint32_t(::emu::wave_exchange(v)[0])')
s = s[:s.index('#define VJ_RT_X0')] + '''
// One bank per fiber so it survives emulator context switches.
const uint32_t* bank[kDownRtThreads][4];
template <uint32_t T> inline void xload(uint64_t x, uint32_t o) {
    bank[threadIdx.x][T] = gp<const uint32_t>(x + o);
}
inline void xwait() {}
template <uint32_t T> inline void dots(const uint32_t (&w)[8], float& h, float& l) {
    const auto a = bank[threadIdx.x][T];
    h = l = 0.f;
    for (int i = 0; i < 8; ++i) dot2(w[i], a[i], a[i+8], h, l);
}
''' + s[s.index('struct Task'):]
s = s[:s.index('__device__ __forceinline__ uint32_t bfi')] + '''
inline uint32_t bfi(uint32_t m, uint32_t a, uint32_t b) { return (m & a) | (~m & b); }
inline uint32_t signs7(uint32_t s) {
    const uint32_t hi = s << 24 | (__builtin_popcount(s) << 31);
    return (s << 9) | hi;
}
''' + s[s.index('__device__ __forceinline__ void put_signs'):]
s = s.replace('const auto args = [] { return (Late<DownRowsKA>)__builtin_amdgcn_kernarg_segment_ptr(); };',
              'const auto args = [&] { return &k; };')
s = re.sub(r'extern "C" __global__ .*? void VJ_HY_NAME', 'void VJ_HY_NAME', s)
s = s.replace('asm volatile("s_waitcnt vmcnt(0)" ::: "memory");', '::emu::wave_exchange(0);')
s = re.sub(r'asm(?: volatile)?\("" [^;]*;', '(void)0;', s)
s = s.replace('__hip_atomic_fetch_add((uint32_t*)c, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)',
              '__atomic_fetch_add(c, 1u, __ATOMIC_ACQ_REL)')
assert 'asm(' not in s and 'asm volatile' not in s and 'void VJ_HY_NAME' in s
print(s)
