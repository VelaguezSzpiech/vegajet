from pathlib import Path
import difflib,re
base=Path('../w59_astra_dual/tile_pair.hip').read_text()
# Lane groups are 4x4; second copy at lanes 16..31 is identical.
helper='''// Preserve the ordered four adds. Bit-mode DS swizzle clears only
// the two row or column bits, then ORs in the source coordinate.
template<unsigned mask, unsigned src>
__device__ __forceinline__ float pick(float x) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(
        __builtin_bit_cast(int, x), (31 ^ mask) | (src << 5)));
}

'''
base=base.replace('__device__ __forceinline__ void dual_mix',helper+'__device__ __forceinline__ void dual_mix')
for i in range(4):
    for v in ['c','e']:
        base=base.replace(f'__shfl({v}, static_cast<int>(rr * 4u'+(f' + {i}u' if i else '')+'), 32)',f'pick<3, {i}>({v})')
    base=base.replace('__shfl(c, static_cast<int>('+(f'{4*i}u + ' if i else '')+'col), 32)',f'pick<12, {4*i}>(c)')
base=base.replace('idx = lane & 15u, rr = idx >> 2, col = idx & 3u','idx = lane & 15u, rr = idx >> 2')
a=base[:base.index('        const unsigned logical')]+'''        // A lane owns one scalar component of the original float4 chain.
        const unsigned off = (wg & 1) * 512 + tid;
        const auto xp = vjgc<float>(a.x) + off;
        const auto wp = vjgc<float>(a.hc_fn) + mul_bits6(row, hcdim) + off;
        float dot4 = 0.f, sq4 = 0.f;
#pragma unroll 5
        for (unsigned i = 0; i < 20; ++i) {
            float x = ld_f32<false>(xp + i * 1024);
            float w = ld_f32<false>(wp + i * 1024);
            dot4 = fmaf(x, w, dot4);
            if (!row) sq4 = fmaf(x, x, sq4);
        }
        __shared__ float4 dots[128], squares[128];
        reinterpret_cast<float*>(dots)[tid] = dot4;
        if (!row) reinterpret_cast<float*>(squares)[tid] = sq4;
        __syncthreads();
        const unsigned logical = (wg & 1)*128 + tid;
        if (tid < 128) {
            const auto fold = [](float4 z) { return warp32_sum((z.x + z.y) + (z.z + z.w)); };
            const float dot = fold(dots[tid]);
            float x2v = 0.f;
            if (!row) x2v = fold(squares[tid]);
'''+base[base.index('            if (lane == 0u)'):]
# Mix and projection paths are WG-uniform and mutually exclusive.
a=a.replace('Args& a) {\n    using namespace vjhcv2;', 'Args& a, float4* dots) {\n    using namespace vjhcv2;').replace('__shared__ float4 dots[128], squares[128];','auto squares = dots + 128;')
tile='    __shared__ union { float4 raw[512]; PackedRow pack; } tile;\n'
a=a.replace(tile,'').replace('    if (wg < vjsol::kMix)',tile+'    if (wg < vjsol::kMix)').replace('dual_mix(h);','dual_mix(h, tile.raw);')
Path('vj_ds41_sol_dual.hip').write_text(a)
b=base.replace('kMixBlocks * 2','kMixBlocks').replace('wg >> 1','wg').replace('(wg & 1)*128 + tid','tid').replace('if (tid < 128) {','{').replace('vjsol::kMix','24u').replace('512, 6','256, 6').replace('vjsol::kDualThreads','256').replace('Distribute the eight original half-wave sums across two WGs','One WG owns all eight original half-wave sums')
b=b.replace('All eight waves load H, four reproduce the','All four waves load H and reproduce the').replace('PackedRow& stage, float4* prefix, float4* tail','PackedRow& stage, float4* tail')
b=b[:b.index('#pragma unroll 1\n    for (unsigned j = t;')]+'''    float4 saved{};
    float4 ss{};
#pragma unroll 1
    for (unsigned k = 0; k < 5; ++k) {
        const float4 z = load_y(t + k * 256);
        if (!k) saved = z;
        else tail[t + (k - 1) * 256] = z;
        ss.x = fmaf(z.x, z.x, ss.x);
        ss.y = fmaf(z.y, z.y, ss.y);
        ss.z = fmaf(z.z, z.z, ss.z);
        ss.w = fmaf(z.w, z.w, ss.w);
    }
    const float r = warp32_sum((ss.x + ss.y) + (ss.z + ss.w));
    if (!(t & 31)) partial[t / 32] = r;
'''+b[b.index('    __syncthreads();\n    float total'):]
b=b.replace('i < 3;','i < 5;').replace('tail[j - 512]','tail[j - 256]').replace('        if (j >= 1280) break;\n','')
b=b[:b.index('    // Only the first 400')]+'''    __shared__ PackedRow stage;
    __shared__ float4 tail[1024];
    collapse(h, group == 0, stage, tail);
'''+b[b.index('    const auto w = tb_make_srd'):]
b=b.replace('vjsol::dual_row(kv ? group - g.grid_a : group, t, 0)','(kv ? group - g.grid_a : group) * 16 + t / 32').replace('k + 16 * 160','k + 8 * 160').replace('row + 16,','row + 8,')
b=b.replace('PackedRow& stage, float4* tail','PackedRow& stage, float4* prefix, float4* tail').replace('    float4 saved{};\n','').replace('if (!k) saved = z;','if (k < 2) prefix[t + k * 256] = z;').replace('tail[t + (k - 1)','tail[t + (k - 2)').replace('    __syncthreads();\n    float total','    // Same-lane reloads before the barrier frees prefix for packed writes.\n    const auto first = prefix[t], second = prefix[t + 256];\n    __syncthreads();\n    float total').replace('i ? tail[j - 256] : saved','i == 0 ? first : i == 1 ? second : tail[j - 512]').replace('    __shared__ PackedRow stage;\n    __shared__ float4 tail[1024];\n    collapse(h, group == 0, stage, tail);',tile+'''    __shared__ float4 tail[768];
    auto& stage = tile.pack;
    collapse(h, group == 0, stage, tile.raw, tail);''')
# W59 register scheduling contract. Bounds specify a maximum, NOT the launch size.
b=b.replace('extern "C" __global__ __launch_bounds__(256, 6)', '// Requires 136 x 256. Conservative compiler maximum keeps W59 register scheduling.\nextern "C" __global__ __launch_bounds__(512, 6)')
full=b
# Rejected stripe prototype, not used.
b=b.replace('lo[160], hi[160]', 'lo[32], hi[32]').replace('scale[160]', 'scale[32]').replace('sum[160]', 'sum[32]').replace('PackedRow& stage','PackedRow* stage').replace('PackedRow pack;', 'PackedRow pack[5];').replace('const auto first = prefix[t], second = prefix[t + 256];','const auto first = prefix[t];').replace('    auto& lo = stage.lo;\n    auto& hi = stage.hi;','    static_assert(sizeof(PackedRow) * 3 <= 4096);').replace('i == 1 ? second : tail[j - 512];','i == 1 ? prefix[t + 256] : tail[j - 512];\n        // All reads of stripe 1 must finish before stripe 3 can overwrite it.\n        if (i == 1) __syncthreads();\n        auto& lo = stage[i].lo;\n        auto& hi = stage[i].hi;').replace('(j / 8) * 4','(t / 8) * 4').replace('stage.sum[j / 8]', 'stage[i].sum[t / 8]').replace('stage.scale[j / 8]', 'stage[i].scale[t / 8]').replace('stage.lo, stage.hi, stage.scale, stage.sum, lane + k','stage[k/32].lo, stage[k/32].hi, stage[k/32].scale, stage[k/32].sum, lane')
b=full.replace('const unsigned j = t + i * 256;', '''unsigned j = t + i * 256;
        // Recompute cheap low bits rather than pinning them across both loops.
        asm volatile("" : "+v"(j));''')
Path('vj_ds41_sol_dual_256.hip').write_text(b)
p='core/vm_engine.cpp';old=Path('../repo/'+p).read_text();new=old.replace('g.rows_a / vjsol::kDualRows','g.rows_a / 16').replace('g.rows_b / vjsol::kDualRows','g.rows_b / 16').replace('dsp->wg_x = vjsol::kDualThreads; dsp->grid_x = vjsol::kDualGrid * dsp->wg_x;', 'dsp->wg_x = 256; dsp->grid_x = (24 + g.grid_a + g.grid_b) * dsp->wg_x;')
Path('vm_engine.cpp.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+p,'b/'+p)))
