"""gen.py OUT: dense kernels for M=2 and M=3 rows from the one-row source: every weight is read and unpacked once, each row keeps
its own stationary activations, sums and store in the order of the one-row kernel. The source of the one-row kernel is not changed."""
import re,sys
S=open('/srv/dev/projects/ds41-iq1m/clrace2/src/ops/kernels/vj_ds41_iq1m_dense_row1.hip').read()
def r(a,b,n=1):
    global S
    c=S.count(a); assert c==n,(c,n,a[:70]); S=S.replace(a,b)
r('// One-row exact FP32 x {Q5_K, Q5_K GU, Q8_0} dense kernels with stationary activations (gfx906, v2 in-place).',
  '// Two- and three-row variants of vj_ds41_iq1m_dense_row1.hip: weights read and unpacked once, stationary activations of M rows,\n// per row the arithmetic and the order of sums of the one-row kernel (each row is bit-equal to a one-row launch).')
S=re.sub(r'#ifndef VJ_ROW1_VGPR.*?(?=\nnamespace \{)','''#ifndef VJ_ROWM_M
#error VJ_ROWM_M must be 2 or 3
#endif
#define VJ_ROWM_CAT2(a, b, c) a##b##c
#define VJ_ROWM_CAT(a, b, c) VJ_ROWM_CAT2(a, b, c)
#define VJ_ROWM_NAME(a, c) VJ_ROWM_CAT(a, VJ_ROWM_M, c)
#ifndef VJ_ROWM_VGPR
#define VJ_ROWM_VGPR 84
#endif
#ifndef VJ_ROWM_Q8_VGPR
#define VJ_ROWM_Q8_VGPR 84
#endif
static constexpr uint32_t kM = VJ_ROWM_M;
#define FORM for (uint32_t m = 0u; m < kM; ++m)
''',S,flags=re.S)
S=S.replace('__launch_bounds__(320, VJ_ROW1_WAVES) __attribute__((amdgpu_num_vgpr(VJ_ROW1_VGPR)))','__launch_bounds__(320) __attribute__((amdgpu_num_vgpr(VJ_ROWM_VGPR)))')
S=S.replace('__launch_bounds__(320, VJ_ROW1_Q8_WAVES) __attribute__((amdgpu_num_vgpr(VJ_ROW1_Q8_VGPR)))','__launch_bounds__(320) __attribute__((amdgpu_num_vgpr(VJ_ROWM_Q8_VGPR)))')
for a in('dense_q5k_row1_f32','dense_q5k_gu_row1_f32','dense_q8_0_row1_f32'):
    S=re.sub(r'^void vj_ds41_iq1m_'+a+r'\(',lambda x:'void VJ_ROWM_NAME(vj_ds41_iq1m_'+a.replace('1_f32','')+', _f32)(',S,flags=re.M)
S=S.replace('__shared__ float part[1024];','__shared__ float part[kM][1024];')
# evaluation of one tuple for M rows
a=S.index('__device__ __forceinline__ float eval_q5_tuple('); b=S.index('// Uniform scalar partition')
S=S[:a]+'''__device__ __forceinline__ void eval_q5_tuple(
    const Q5Tuple& c, const float (&x0)[kM][8], const float (&x1)[kM][8], const float (&s0)[kM], const float (&s1)[kM],
    uint32_t ib, bool g_lt2, uint32_t perm_sel_g, float (&prev)[kM], float (&acc)[kM]) {
    const uint32_t h0 = c.hi.x >> ib;
    const uint32_t h1 = c.hi.y >> ib;
    float d0[kM], d1[kM], w[4];
    const auto dots = [&](uint32_t v, const float (&x)[kM][8], uint32_t o, float (&d)[kM], bool first) {
        w[0] = ubyte_f32<0>(v); w[1] = ubyte_f32<1>(v); w[2] = ubyte_f32<2>(v); w[3] = ubyte_f32<3>(v);
        FORM {
            float q = fmaf(w[0], x[m][o], first ? 0.f : d[m]);
            q = fmaf(w[1], x[m][o + 1u], q);
            q = fmaf(w[2], x[m][o + 2u], q);
            d[m] = fmaf(w[3], x[m][o + 3u], q);
        }
    };
    dots((c.lo.x & 0x0f0f0f0fu) | ((h0 << 4) & 0x10101010u), x0, 0u, d0, true);
    FORM prev[m] = dpp_add_xor1_nonop(prev[m], d0[m]);
    dots((c.lo.y & 0x0f0f0f0fu) | ((h1 << 4) & 0x10101010u), x0, 4u, d0, false);
    FORM prev[m] = dpp_add_xor2_nonop(prev[m], d0[m]);
    __builtin_amdgcn_sched_barrier(0);
    dots(((c.lo.x >> 4) & 0x0f0f0f0fu) | ((h0 << 3) & 0x10101010u), x1, 0u, d1, true);
    FORM prev[m] = dpp_add_shr4_nonop(prev[m], d1[m]);
    dots(((c.lo.y >> 4) & 0x0f0f0f0fu) | ((h1 << 3) & 0x10101010u), x1, 4u, d1, false);
    FORM prev[m] = dpp_add_shr8_nonop(prev[m], d1[m]);

    const uint32_t w_lo = g_lt2 ? c.h.halves : c.h.scales;
    const uint32_t w_hi = g_lt2 ? c.h.scales : c.h.mins;
    const uint32_t g24  = byte_perm(w_hi, w_lo, perm_sel_g);
    const float sc0 = static_cast<float>(g24 & 63u);
    const float sc1 = static_cast<float>((g24 >> 6) & 63u);
    const float mn0 = static_cast<float>((g24 >> 12) & 63u);
    const float mn1 = static_cast<float>(g24 >> 18);
    const float ds = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(c.h.extra)));
    const float dm = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(c.h.extra >> 16)));
    FORM acc[m] = ds * fmaf(sc0, d0[m], sc1 * d1[m]) - dm * fmaf(mn0, s0[m], mn1 * s1[m]);
}

__device__ __forceinline__ void store_part(float (&part)[kM][1024], uint32_t slot, const float (&v)[kM]) {
    FORM part[m][slot] = v[m];
}

'''+S[b:]
load='''    float x0[8], x1[8];
    __builtin_memcpy(x0, xp + ((t & 3u) << 3) + (ib << 5), 32);
    __builtin_memcpy(x1, xp + ((t & 3u) << 3) + (ib << 5) + 32u, 32);
    const float s0 = ((x0[0] + x0[1]) + (x0[2] + x0[3])) + ((x0[4] + x0[5]) + (x0[6] + x0[7]));
    const float s1 = ((x1[0] + x1[1]) + (x1[2] + x1[3])) + ((x1[4] + x1[5]) + (x1[6] + x1[7]));
'''
new='''    float x0[kM][8], x1[kM][8], s0[kM], s1[kM];
    FORM {
        const auto xm = xp + static_cast<uint64_t>(m) * a.x_stride + (((t & 3u) << 3) + (ib << 5));
        __builtin_memcpy(x0[m], xm, 32);
        __builtin_memcpy(x1[m], xm + 32u, 32);
    }
    FORM {
        s0[m] = ((x0[m][0] + x0[m][1]) + (x0[m][2] + x0[m][3])) + ((x0[m][4] + x0[m][5]) + (x0[m][6] + x0[m][7]));
        s1[m] = ((x1[m][0] + x1[m][1]) + (x1[m][2] + x1[m][3])) + ((x1[m][4] + x1[m][5]) + (x1[m][6] + x1[m][7]));
    }
'''
r(load,new,2)
S=S.replace('float prev_acc = 0.f;','float prev_acc[kM];\n        FORM prev_acc[m] = 0.f;')
S=re.sub(r'const float (acc0|acc1|acc_g|acc_u) = eval_q5_tuple\((.*?), prev_acc\);',r'float \1[kM];\n        eval_q5_tuple(\2, prev_acc, \1);',S)
S=re.sub(r'const float (acc0|acc1) = eval_q8_tuple\((.*?), prev_acc\);',r'float \1[kM];\n        eval_q8_tuple(\2, prev_acc, \1);',S)
S=re.sub(r'prev_acc = (acc0|acc1|acc_g|acc_u);',r'FORM prev_acc[m] = \1[m];',S)
S=re.sub(r'if \(t == (15u|12u)\) part\[slot\] = prev_acc;',r'if (t == \1) store_part(part, slot, prev_acc);',S)
S=re.sub(r'prev_acc = (reduce16_\w+)\(prev_acc\);',r'FORM prev_acc[m] = \1(prev_acc[m]);',S)
r('''        float dummy = 0.f;
        float acc = eval_q5_tuple(tail, x0, x1, s0, s1, ib, g_lt2, perm_sel_g, dummy);
        acc = reduce16_to15(acc);
        if (t == 15u && r_idx < n) part[__mul24(r_idx, nblk) + t_blk] = acc;''','''        float dummy[kM], acc[kM];
        FORM dummy[m] = 0.f;
        eval_q5_tuple(tail, x0, x1, s0, s1, ib, g_lt2, perm_sel_g, dummy, acc);
        FORM acc[m] = reduce16_to15(acc[m]);
        if (t == 15u && r_idx < n) store_part(part, __mul24(r_idx, nblk) + t_blk, acc);''')
r('''        float s = 0.f;
        const uint32_t base_slot = __mul24(tid, nblk);
        for (uint32_t b = 0u; b < nblk; ++b) s += part[base_slot + b];
        const auto out = as_global<float>(a.y_out) + (static_cast<uint64_t>(grp) * a.rows + row0 + tid);
        *out = (a.add_to_out & 1u) ? (*out + s) : s;''','''        const uint32_t base_slot = __mul24(tid, nblk);
        FORM {
            float s = 0.f;
            for (uint32_t b = 0u; b < nblk; ++b) s += part[m][base_slot + b];
            const auto out = as_global<float>(a.y_out) + (static_cast<uint64_t>(m) * a.y_stride + static_cast<uint64_t>(grp) * a.rows + row0 + tid);
            *out = (a.add_to_out & 1u) ? (*out + s) : s;
        }''',2)
r('''        float g = 0.f, u = 0.f;
        const uint32_t g_base = __mul24(tid << 1, nblk);
        const uint32_t u_base = g_base + nblk;
        for (uint32_t b = 0u; b < nblk; ++b) {
            g += part[g_base + b];
            u += part[u_base + b];
        }
        as_global<float>(a.y_out)[row0 + tid] = clamped_swiglu(g, u, a.clamp);''','''        const uint32_t g_base = __mul24(tid << 1, nblk);
        const uint32_t u_base = g_base + nblk;
        FORM {
            float g = 0.f, u = 0.f;
            for (uint32_t b = 0u; b < nblk; ++b) {
                g += part[m][g_base + b];
                u += part[m][u_base + b];
            }
            as_global<float>(a.y_out)[static_cast<uint64_t>(m) * a.y_stride + row0 + tid] = clamped_swiglu(g, u, a.clamp);
        }''')
a=S.index('__device__ __forceinline__ float eval_q8_tuple('); b=S.index('} // namespace',a)
S=S[:a]+'''__device__ __forceinline__ void eval_q8_tuple(
    const Q8Tuple& c, const float (&x)[kM][16], uint32_t d_shift, uint32_t t, float (&prev)[kM], float (&acc)[kM]) {
    float dot[kM], w[4];
    const auto dots = [&](uint32_t v, uint32_t o) {
        w[0] = sbyte_f32<0>(v); w[1] = sbyte_f32<1>(v); w[2] = sbyte_f32<2>(v); w[3] = sbyte_f32<3>(v);
        FORM {
            float q = fmaf(w[0], x[m][o], o ? dot[m] : 0.f);
            q = fmaf(w[1], x[m][o + 1u], q);
            q = fmaf(w[2], x[m][o + 2u], q);
            dot[m] = fmaf(w[3], x[m][o + 3u], q);
        }
    };
    dots(c.v4.x, 0u);
    FORM prev[m] = dpp_add_xor2_nonop(prev[m], dot[m]);
    dots(c.v4.y, 4u);
    FORM prev[m] = dpp_add_shr4_nonop(prev[m], dot[m]);
    dots(c.v4.z, 8u);
    FORM prev[m] = dpp_add_shr8_nonop(prev[m], dot[m]);
    dots(c.v4.w, 12u);
    const float d = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(c.d2 >> d_shift)));
    FORM {
#ifdef VJ_DENSE_HOST_CHECK
        const float pair_dot = dot[m] + __shfl_xor(dot[m], 1);
#else
        float pair_dot;
        asm volatile(
            "s_nop 1\\n\\t"
            "v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0"
            : "=&v"(pair_dot) : "v"(dot[m]));
#endif
        acc[m] = (t & 1u) ? 0.f : (d * pair_dot);
    }
}
'''+S[b:]
r('''    float x[16];
    __builtin_memcpy(x, xp + (t << 4), 64);''','''    float x[kM][16];
    FORM __builtin_memcpy(x[m], xp + static_cast<uint64_t>(m) * a.x_stride + (t << 4), 64);''')
S='\n'.join(l for l in S.split('\n') if not l.startswith('// v2 improvements')and not l.startswith('// - '))
open(sys.argv[1],'w').write(S)
