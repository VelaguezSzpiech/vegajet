from pathlib import Path
p=Path('ops/kernels/vj_prefill_gemm_q8.hip')
s=(Path('../repo')/p).read_text()
def replace(a,b,t):
 global s
 i=s.index(a); s=s[:i]+t+s[s.index(b,i):]
replace('// One template','// Grid:', '''// Four public entry points retain the same 32/64 x 64 output tiles and 4x4 lane tile.
// Internally stream a 32-code block at a time: one LDS panel plus one register
// panel, with 16 (BT32) or 8 (BT64) W bytes and 8 X bytes per producer.
''')
replace('// m >= M','// Thread mapping', '''// m >= M are clamped on load and masked on store. Every K panel is full.
// The speculative drain uses an out-of-resource MUBUF offset, not a row overread.
//
''')
replace('//   LDS rows','#include', '''//   LDS pitch 9 is coprime to 32. Each K step broadcasts X per 16 lanes and W across groups.
''')
replace('constexpr uint32_t RS','DEV uint32_t u32s','constexpr uint32_t RS = 9u;\n\n')
replace('DEV uint4 rld128','DEV uint32_t rld16','')
replace('DEV uint64_t rld64','// MUBUF store','')
replace('// Per-workgroup LDS','    const uint32_t tid', '''template <uint32_t BT, bool H16>
struct Smem {
    uint32_t w[BN * RS], x[BT * RS];
    float wd[BN], xd[BT * (H16 ? 2 : 1)];
};

template <uint32_t BT, uint32_t NT, bool H16>
DEV void run(Smem<BT, H16>& sm, Args a) {
    constexpr uint32_t NTY = NT / 16u, TPT = 4, DWW = 8 * BN / NT;
    static_assert(NT == BT * 4 && (BT == 32 || BT == 64));
''')
replace('    const uint32_t kt_end','        // ---- 4x4 micro-tile', '''    // A block is exactly 32 codes. The producer's slice is already in wbase/xbase.
    using W = __conditional_t<BT == 32, uint4, uint2>;
    struct Panel { W w; uint2 x; uint32_t wd, xd; };
    const uint32_t blocks = K >> 5;
    auto fetch = [&](uint32_t b) {
        constexpr uint32_t oob = 0x7fffffffu; // resource size, exclusive
        const bool ok = b < blocks;
        const uint32_t wo = ok ? wbase + b*32u : oob;
        Panel p;
        if constexpr (BT == 32)
            p.w = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rw, wo, 0, 0));
        else
            p.w = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(rw, wo, 0, 0));
        p.x = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(rx, ok ? xbase+b*32u : oob, 0, 0));
        p.wd = rld16(rws, ok ? wgrow*wds_ld + b*wds_bs : oob);
        p.xd = rld32(rxs, ok ? xgrow*xds_ld + b*xds_bs + (H16 ? (xsub & 1u)*4u : 0u) : oob);
        return p;
    };
    Panel cur = fetch(0);
#pragma unroll 1
    for (uint32_t kt = 0; kt < blocks; ++kt) {
        uint32_t* w = sm.w + wl*RS + wsub*DWW;
        w[0] = cur.w.x; w[1] = cur.w.y;
        if constexpr (BT == 32) { w[2] = cur.w.z; w[3] = cur.w.w; }
        uint32_t* x = sm.x + xl*RS + xsub*2u;
        x[0] = cur.x.x; x[1] = cur.x.y;
        if (tid < BN) sm.wd[tid] = bfw ? bf16f(cur.wd) : f16f(cur.wd);
        if (tid < BT*(H16 ? 2u : 1u)) sm.xd[tid] = __uint_as_float(cur.xd);
        __syncthreads();
        cur = fetch(kt+1u);
        __builtin_amdgcn_sched_barrier(0);

''')
s=s.replace('__conditional_t','std::conditional_t').replace('#include <stdint.h>','#include <stdint.h>\n#include <type_traits>').replace('xsub * 16u','xsub * 8u').replace('for (uint32_t b = 0u; b < NBT; ++b) {','for (uint32_t b = 0u; b < 1u; ++b) {').replace(', 64, false>(', ', false>(').replace(', 64, true>(', ', true>(')
# BT32 has two more live weight registers. Split the dot tile, not the float reduction.
i=s.index('                int32_t dp['); j=s.index('\n            }\n        }\n        __syncthreads',i)
body=s[i:j]
import re
body='\n'.join(l for l in body.splitlines() if not re.search(r'(xr|xd)[23]|(dp|acc)\[[23]\]',l))
body=body.replace('dp[TPT]', 'dp[2]').replace('j < TPT','j < 2').replace('ty + ', 'ty + pair*NTY + ')
body=re.sub(r'acc\[(\d)\]',r'acc[pair+\1]',body)
from textwrap import indent
s=s[:i]+'''                if constexpr (BT == 32) {
                    // Halve live integer dots to pay for next-panel registers.
                    #pragma unroll
                    for (unsigned pair = 0; pair < 4; pair += 2) {
'''+indent(body,'        ')+'''
                        __builtin_amdgcn_sched_barrier(0);
                    }
                } else {
'''+indent(s[i:j],'    ')+'\n                }'+s[j:]
p.write_text(s)
