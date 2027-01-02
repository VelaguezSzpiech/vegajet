from pathlib import Path
src=Path('../repo/ops/kernels')
s=(src/'vj_ds41_sol_dual.hip').read_text()
m=(src/'vj_ds41_hc_pre_v2.hip').read_text()
# Extract dual-only path, leaving the validation, arrival and Sinkhorn code intact.
m=m[m.index('#ifdef VJ_SOL_DUAL'):m.index('#ifndef VJ_SOL_DUAL')]
import re
m=re.sub(r'#ifdef VJ_SOL_DUAL\n(.*?)(?:#else\n.*?)?#endif\n',r'\1',m,flags=re.S)+'}\n'
m=m.replace('void sol_mix(', 'void dual_mix(')
m=m[:m.index('        // The scalar binder')]+'''        // Group four vector loads before consumption, no loop-carried loads.
        struct Pair { float4 x, w; };
        const auto load = [&](unsigned stripe) {
            unsigned off = (logical + stripe * kThreads) * 4;
            return Pair{ld_f4<false>(xp + off), ld_f4<false>(wp + off)};
        };
        const auto step = [&](Pair p) {
            const float4 xf = p.x, wf = p.w;
'''+m[m.index('            a0 = fmaf'):m.index('            // Bound the live')]+'''        };
#pragma unroll 1
        for (unsigned i = 0; i < 20; i += 2) {
            const Pair p = load(i), q = load(i + 1);
            asm volatile("" :: "v"(__builtin_bit_cast(U4, p.x)), "v"(__builtin_bit_cast(U4, p.w)),
                              "v"(__builtin_bit_cast(U4, q.x)), "v"(__builtin_bit_cast(U4, q.w)) : "memory");
            step(p);
            step(q);
        }
'''+m[m.index('        const float dot'):]
m=m.replace('        if (tid < 128) {','        if (tid < 128) {')
a,b=m.index('        const uint64_t row_off'),m.index('        }\n        __threadfence();')
m=m[:a]+''.join('    '+l if not l.startswith('#') else l for l in m[a:b].splitlines(True))+m[b:]
s=s.replace('namespace vjds41trunk_b {',m+'\nnamespace vjds41trunk_b {').replace('sol_mix(h)','dual_mix(h)')
s=s[:s.index('// Collapse never')]+'''// Cache raw y once in LDS. All eight waves load H, four reproduce the
// original five-term RMS chains. Each wave computes the same ordered inverse.
'''+s[s.index('__device__ __forceinline__ void collapse'):]
s=s.replace('    __shared__ float partial[8], inv;', '''    __shared__ float4 y[1280];
    __shared__ float partial[8];
#pragma unroll 1
    for (unsigned j = t; j < 1280; j += 512) y[j] = load_y(j);
    __syncthreads();''').replace('load_y(t + k * 256)','y[t + k * 256]').replace('float4 z = load_y(j);','float4 z = y[j];')
s=s[:s.index('    if (!t) {')]+'''    float total = partial[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) total += partial[i];
    const float invv = 1.f / sqrtf(total / 5120.f + h.norm_eps);
'''+s[s.index('    auto& lo'):]
s=s.replace('        reinterpret_cast<unsigned*>((j & 4) ? hi : lo)[(j / 8) * 4 + (j & 3)] = u;', '''        // Adjacent lanes implement one even/odd pair of tb_perm_x16_for_w4.
        const unsigned mate = __shfl_xor(u, 1, 32);
        const unsigned packed = (j & 1) ? tb_perm_b32(u, mate, 0x07050301u)
                                        : tb_perm_b32(mate, u, 0x06040200u);
        reinterpret_cast<unsigned*>((j & 4) ? hi : lo)[(j / 8) * 4 + (j & 3)] = packed;
        int sm = tb_dot4(0x01010101u, mate, tb_dot4(0x01010101u, u, 0));
        sm += __shfl_xor(sm, 2, 32);
        sm += __shfl_xor(sm, 4, 32);''').replace('            stage.scale[j / 8]', '            stage.sum[j / 8] = 8 * sm;\n            stage.scale[j / 8]')
s=s[:s.index('    if (t < 160)')]+'''}

// row < 1280. Keep address arithmetic in the 24-bit multiplier.
VJ_TB_DEV unsigned dual_block(unsigned row, unsigned lane) {
    unsigned base;
    asm("v_mul_u32_u24 %0, 0xa0, %1" : "=v"(base) : "v"(row));
    return base + lane;
}

'''+s[s.index('#ifdef VJ_SOL_DUAL_CHAIN'):]
s=s.replace('    const auto& x = stage;\n','')
s=s.replace('PackedRow& stage)', 'PackedRow& stage, float4* y)').replace('    __shared__ float4 y[1280];\n','').replace('    if (t < 256) {','    const float4 saved = y[t];\n    if (t < 256) {').replace('float4 z = y[j];','float4 z = i ? y[j] : saved;')
s=s.replace('    __shared__ PackedRow stage;\n    collapse(h, group == 0, stage);','''    // Only the first 400 float4 slots are reused. The partials barrier
    // protects every lane's saved first vector before any packed write.
    __shared__ union { float4 raw[1280]; PackedRow pack; } tile;
    static_assert(sizeof(PackedRow) <= 512 * sizeof(float4));
    auto& stage = tile.pack;
    collapse(h, group == 0, stage, tile.raw);''')
s=s.replace('PackedRow& stage, float4* y)', 'PackedRow& stage, float4* prefix, float4* tail)').replace('    for (unsigned j = t; j < 1280; j += 512) y[j] = load_y(j);','''    for (unsigned j = t; j < 1280; j += 512) {
        const auto z = load_y(j);
        if (j < 512) prefix[j] = z;
        else tail[j - 512] = z;
    }''').replace('saved = y[t]', 'saved = prefix[t]').replace('float4 ss{};\n#pragma unroll 1', 'float4 ss{};\n#pragma unroll').replace('y[t + k * 256]', 'k == 0 ? saved : k == 1 ? prefix[t + 256] : tail[t + (k - 2) * 256]').replace('i ? y[j]', 'i ? tail[j - 512]').replace('float4 raw[1280]', 'float4 raw[512]').replace('    auto& stage = tile.pack;', '    __shared__ float4 tail[768];\n    auto& stage = tile.pack;').replace('stage, tile.raw);','stage, tile.raw, tail);')
head=s[:s.index('#pragma nounroll')]
tail=s[s.index('    // Nonblocking'):]
Path('tile_pair.hip').write_text(head+'''    // Two independent rows share ten activation dwords per stripe.
    const unsigned row = vjsol::dual_row(kv ? group - g.grid_a : group, t, 0);
    const unsigned lane = t & 31, base = dual_block(row, lane);
    float a0 = 0.f, a1 = 0.f;
#pragma unroll 1
    for (unsigned k = 0; k < 160; k += 32) {
        const auto p = tb_fetch<kW4A8>(w, ws, base * 16, base * 2, k);
        auto q = tb_fetch<kW4A8>(w, ws, base * 16, base * 2, k + 16 * 160);
        const auto acc = [&](TrunkBlock v, float r) {
            return tb_accumulate<kW4A8>(v, stage.lo, stage.hi, stage.scale, stage.sum, lane + k, r);
        };
        a0 = acc(p, a0);
        // Defer second-row nibble expansion until the first accumulator retires.
        auto words = __builtin_bit_cast(vjhcv2::U4, q.lo);
        asm volatile("" : "+v"(words) : "v"(a0));
        q.lo = __builtin_bit_cast(uint4, words);
        a1 = acc(q, a1);
    }
    a0 = tb_half_sum(a0);
    a1 = tb_half_sum(a1);
    if (!lane) {
        tb_store_f32(kv ? g.y_b : g.y_a, row, a0);
        tb_store_f32(kv ? g.y_b : g.y_a, row + 16, a1);
    }
'''+tail)
Path('tile_k.hip').write_text(head+'''#pragma nounroll
    for (unsigned pass = 0; pass < 2; ++pass) {
        const unsigned row = vjsol::dual_row(kv ? group - g.grid_a : group, t, pass);
        const unsigned lane = t & 31, base = dual_block(row, lane);
        const auto fetch = [&](unsigned k) { return tb_fetch<kW4A8>(w, ws, base * 16, base * 2, k); };
        const auto acc = [&](TrunkBlock v, unsigned k, float r) {
            return tb_accumulate<kW4A8>(v, stage.lo, stage.hi, stage.scale, stage.sum, lane + k, r);
        };
        TrunkBlock cur = fetch(0);
        float dot = 0.f;
#pragma unroll 1
        for (unsigned k = 0; k < 128; k += 32) {
            const auto next = fetch(k + 32);
            dot = acc(cur, k, dot);
            cur = next;
        }
        dot = acc(cur, 128, dot);
        const float v = tb_half_sum(dot);
        if (!lane) tb_store_f32(kv ? g.y_b : g.y_a, row, v);
    }
'''+tail)
