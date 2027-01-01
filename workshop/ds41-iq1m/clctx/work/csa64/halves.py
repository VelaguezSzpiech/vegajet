import sys
s=open(sys.argv[1]).read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
r('''__device__ __forceinline__ void fma4(''','''// The same eight steps in two halves, so that several heads need only two of the four registers of the decoded row at a time.
__device__ __forceinline__ float dot4a(const F4& ql, const uint32_t* p) { float d = mix_first(ql.x, p[0]); d = mix_hi(ql.y, p[0], d); d = mix_lo(ql.z, p[1], d); return mix_hi(ql.w, p[1], d); }
__device__ __forceinline__ float dot4b(const F4& qh, const uint32_t* p, float d) { d = mix_lo(qh.x, p[0], d); d = mix_hi(qh.y, p[0], d); d = mix_lo(qh.z, p[1], d); return mix_hi(qh.w, p[1], d); }
__device__ __forceinline__ void fma4(''')
i=s.index('    auto win_dec = '); j=s.index('    auto cmp_dec = ')
s=s[:i]+'''    // A row under way, decoded half by half: raw codes of a window row, or the even and odd codes of a selected one.
    struct WinRow { U2 w; __device__ __forceinline__ void half(uint32_t k, uint32_t* p) const { const uint32_t v = k ? w.y : w.x; p[0] = e4_pair(iq_e2::perm(v, v, 0x010c000cu)); p[1] = e4_pair(iq_e2::perm(v, v, 0x030c020cu)); } };
    struct CmpRow { uint32_t ev, od; __device__ __forceinline__ void half(uint32_t k, uint32_t* p) const {
        p[0] = iq_e2::perm(od, ev, k ? 0x060c020cu : 0x040c000cu); p[1] = iq_e2::perm(od, ev, k ? 0x070c030cu : 0x050c010cu); } };
'''+s[j:]
r('const uint32_t o4 = codes_at(); uint32_t p[4];\n        if (nwb)','const uint32_t o4 = codes_at();\n        if (nwb)')
r('win_dec(W0.w, p); float bs','const WinRow p{W0.w}; float bs')
import re
n=len(re.findall(r'cmp_dec\((C0\.w|W0\.w\.x), p\);',s)); assert n==1
s=re.sub(r'cmp_dec\((C0\.w|W0\.w\.x), p\);',r'const CmpRow p{iq_e2::halves(\1), iq_e2::halves(\1 >> 4)};',s)
n=len(re.findall(r'cmp_dec\((C1\.w|W1\.w\.x), p\);',s)); assert n==1
s=re.sub(r'cmp_dec\((C1\.w|W1\.w\.x), p\);',r'const CmpRow p{iq_e2::halves(\1), iq_e2::halves(\1 >> 4)};',s)
r('[&](uint32_t i, const uint32_t* p, float bs) {\n        float d[H];','[&](uint32_t i, const auto& row, float bs) {\n        float d[H]; uint32_t p[2]; row.half(0u, p);')
r('''{ d[h] = dot8p(q[h][0], q[h][1], p) * bs; SB; }''','''d[h] = dot4a(q[h][0], p);
        SB; row.half(1u, p);
        #pragma unroll
        for (uint32_t h = 0u; h < H; ++h) d[h] = dot4b(q[h][1], p, d[h]) * bs;
        SB;''')
r('[&](uint32_t, const uint32_t* p, float bs) {\n            uint32_t raw[H];','[&](uint32_t, const auto& row, float bs) {\n            uint32_t raw[H], p[2]; float eh[H];')
i=s.index('            #pragma unroll\n            for (uint32_t h = 0u; h < H; ++h) {\n                float e = __builtin_bit_cast'); j=s.index('        });\n    };\n    weigh(nw + nc);')
s=s[:i]+'''            row.half(0u, p);
            #pragma unroll
            for (uint32_t h = 0u; h < H; ++h) {
                eh[h] = __builtin_bit_cast(float, raw[h] & 0x7fffffffu); add_weight(ac[h], raw[h], eh[h]);
                F4& x = ac[h][0]; const float wb = eh[h] * bs;
                x.x = mix_lo(wb, p[0], x.x); x.y = mix_hi(wb, p[0], x.y); x.z = mix_lo(wb, p[1], x.z); x.w = mix_hi(wb, p[1], x.w); SB;
            }
            row.half(1u, p);
            #pragma unroll
            for (uint32_t h = 0u; h < H; ++h) {
                F4& y = ac[h][1]; const float wb = eh[h] * bs;
                y.x = mix_lo(wb, p[0], y.x); y.y = mix_hi(wb, p[0], y.y); y.z = mix_lo(wb, p[1], y.z); y.w = mix_hi(wb, p[1], y.w); SB;
            }
'''+s[j:]
open(sys.argv[2],'w').write(s)
