from pathlib import Path
w=Path('work');k=Path('src/ops/kernels/q4')
s=(w/'scan10.inc').read_text().split('extern "C"')[0]
s=s.replace('template<unsigned D,bool F>','template<unsigned D>').replace('add10','index_pair').replace('    if constexpr(!F)return a+vjred::lane_xor<D>(b);\n','').replace(',Dpp>', '>').replace('template<unsigned B,bool Early,bool Dpp,bool Bar>\n__device__ __forceinline__ void scan10(const AttnSplitKA ka){','''// Reduce one block at a time; load the scale with the four code words.
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_index_dpp(const AttnSplitKA ka) {
    constexpr unsigned B = 32;''').replace('if constexpr(Early)scale=', 'scale=').replace('            if constexpr(Bar) { Q4_SCHED_BARRIER(); }\n','').replace('            if constexpr(!Early)scale = buf_ld<uint32_t>(keys,(b-i)*kPackIdx+128u);\n','')
v=(w/'val10.inc').read_text().split('extern "C"')[0]
v=v[v.index('// Aligned'):].replace('template<unsigned Mode,unsigned Tile,unsigned Deq>\n__device__ __forceinline__ void lane_values(const AttnSplitKA& ka) {','extern "C" __global__ __launch_bounds__(1024) void vj_q4_values_lane(const AttnSplitKA ka) {').replace('constexpr bool SrdV=true;', 'constexpr unsigned Tile=2;').replace('Mode==1?token:','').replace('Mode==1?x*kPackValue:x','x').replace('SrdV?buf_ld<uint8_t>(buf,b):v[b]', 'buf_ld<uint8_t>(buf,b)').replace('SrdV?buf_ld<uint16_t>(buf,s):*reinterpret_cast<const uint16_t*>(v+s)','buf_ld<uint16_t>(buf,s)').replace('Deq ? int32_t(code << (28u-4u*(c&1u)))>>28 : int32_t(code << (c&1u ? 24u:28u)) >> 28','int32_t(code << (28u-4u*(c&1u)))>>28')
v=v[:v.index('    if constexpr(Tile==0)')] + '''    // Two heads at a time: each owner consumes all 32 parts in index order.
    {
''' +v[v.index('        __shared__ float tile'):].replace('Tile?Tile:1','Tile')
g=(k/'vj_q4_gemv.hip').read_text();g=g[g.index('#ifdef Q4_EMU\ntemplate<uint32_t O> inline float row_swap'):g.index('template<bool Full, uint32_t W>\n__device__ __forceinline__ void row_pairs')]
o=(w/'out10.inc').read_text();o=o[o.index('    __shared__'):]
o=o.replace('    const bool hi=Pitch==128 || lane+64<stride;', '    constexpr bool hi=true;').replace('            if constexpr(!Stage)publish','            publish').replace('            if constexpr(Stage==2)if(!h&&more)publish(bank^1,x0,x1,scale);\n','').replace('        if constexpr(Stage==1)if(more)publish(bank^1,x0,x1,scale);\n','')
o='''// Q8 2048x2048 full output. Same tree as vj_q4_out_rows. Each of the
// first four waves publishes a chat to the opposite bank before the dots.
extern "C" __global__ __launch_bounds__(640) __attribute__((amdgpu_waves_per_eu(5)))
void vj_q4_full_pipe(const GemvKA a) {
    constexpr unsigned W=10,T=4,Pitch=128;
'''+o
o=(g+o).replace('Q4_FORGET','ATTN_FORGET').replace('row_swap','attn_swap').replace('row_sum8','attn_sum8').replace('half_times','attn_half_times')+'\n#undef ATTN_FORGET\n'
(k/'q4_attn_tiles.hiph').write_text('// SPDX-License-Identifier: AGPL-3.0-only\n#include <type_traits>\n\n'+s+v+'\n'+o)
PYEND=0
