from pathlib import Path
src=Path('origin')
out=Path('staged/ops/kernels/m5n')
aux=Path('code/ops/kernels/m5n')
def put(name,txt):
 (out/name).write_text(txt)
p=(src/'m5n_dev.hiph').read_text()
i=p.index('// Four E2M1 codes')
p=p[:i]+'''#ifdef M5N_EX8
// The compact loader permutes the low three code bits into this table. The high bit adds eight.
// Each byte stays in [104, 152], so the addition cannot carry into its neighbour.
__device__ __forceinline__ uint32_t e2m1_twice(uint32_t n) {
    const uint32_t a = perm8(0x9084807eu, 0x7a787468u, n & 0x07070707u);
    return (a + (n & 0x08080808u)) ^ 0x80808080u;
}
#endif

'''+p[i:]
p=p.replace('uint32_t e2m1_i8(uint32_t n) {','''uint32_t e2m1_i8(uint32_t n) {
#ifdef M5N_EX8
    const uint32_t twice = e2m1_twice(n);
    return (twice & 0x80808080u) | ((twice >> 1u) & 0x7f7f7f7fu);
#else''').replace('return (neg & m) | (pos & ~m);','return (neg & m) | (pos & ~m);\n#endif')
put('m5n_dev.hiph',p)
# Keep all other modules available in their original format. Separate decoders for re-encoded experts only.
p=(src/'vj_m5n_moe.hip').read_text()
p=p.replace('extern "C"', '#ifndef M5N_EX8\nextern "C"',1)
p=p.replace('extern "C" __global__ __launch_bounds__(256) void vj_m5n_moe_up', '#endif\nextern "C" __global__ __launch_bounds__(256) void vj_m5n_moe_up')
p=p.replace('extern "C" __global__ __launch_bounds__(64) __attribute__', '#ifndef M5N_EX8\nextern "C" __global__ __launch_bounds__(64) __attribute__')
put('vj_m5n_moe.hip',p.rstrip()+'\n#endif\n')
p=(src/'vj_m5n_moe_body.hiph').read_text()
p=p.replace('uint32_t first = row * (C / 32u) + b0, nb = b1 > b0 ? b1 - b0 : 0u;', '''// Expert rows and dimensions are below 2048. Keep the product in a single gfx906 instruction.
#ifdef M5N_EX8
    uint32_t first = __umul24(row, C / 32u) + b0, nb = b1 > b0 ? b1 - b0 : 0u;
#else
    uint32_t first = row * (C / 32u) + b0, nb = b1 > b0 ? b1 - b0 : 0u;
#endif''')
p=p.replace('            quant_store64(v, a.h + slot * a.hs + tile * 64u, a.hsc + slot * (a.hs / 32u) + tile * 2u, count);','''#ifdef M5N_EX8
            const uint32_t start = __umul24(slot, a.hs);
            quant_store64(v, a.h + start + tile * 64u, a.hsc + start / 32u + tile * 2u, count);
#else
            quant_store64(v, a.h + slot * a.hs + tile * 64u, a.hsc + slot * (a.hs / 32u) + tile * 2u, count);
#endif''')
p=p.replace('        act[t] = a.h + slot * a.hs;\n        acts[t] = a.hsc + slot * (a.hs / 32u);','''#ifdef M5N_EX8
        const uint32_t start = __umul24(slot, a.hs);
        act[t] = a.h + start;
        acts[t] = a.hsc + start / 32u;
#else
        act[t] = a.h + slot * a.hs;
        acts[t] = a.hsc + slot * (a.hs / 32u);
#endif''')
put('vj_m5n_moe_body.hiph',p)
p=(aux/'vj_m5n_moe_prefill.hip').read_text()
for i,c in [(1,'#ifndef M5N_EX8'),(2,'#endif\n#if !defined(M5N_EX8) || defined(M5N_EX8_UP)'),(4,'#endif\n#ifndef M5N_EX8'),(5,'#endif\n#if !defined(M5N_EX8) || !defined(M5N_EX8_UP)'),(7,'#endif\n#ifndef M5N_EX8')]:
 k='// '+str(i)+('. ' if i!=7 else '-8. ')
 ix=p.index(k,p.index('}  // namespace'))
 p=p[:ix]+c+'\n'+p[ix:]
p=p[:p.rindex('}  // namespace')]+'#endif\n'+p[p.rindex('}  // namespace'):]
p=p.replace('L.q[b&63u]', 'L.q[b & 63u]').replace('L.s[b&63u]', 'L.s[b & 63u]')
p=p.replace('__umul24(sref[k],768u)','sref[k] * 768u')
import re
p=re.sub(r'__umul24\(([^,\n]+),([^ \n])',r'__umul24(\1, \2',p)
put('vj_m5n_moe_prefill.hip',p)
p=Path('plan8.hip').read_text()
p=p.replace('void pick(', 'void vj_m5n_pick(').replace('void group8(', 'void vj_m5n_group(').replace('GROUP','M5N_GROUP')
p=p.replace('#include "ops/kernels/m5n/vj_m5n_ar.hiph"', '''#if M5N_GROUP != 4 && M5N_GROUP != 8
#error Expected groups of four or eight
#endif
#ifdef M5N_ROUTE_PLAN
#include "ops/kernels/m5n/vj_m5n_ar.hiph"''')
p+='''#else
#ifdef M5N_ROUTE_UP
#define UP 1
#define BLOCK 256
#include "ops/kernels/m5n/vj_m5n_moe_m_body.hiph"
#else
#define UP 0
#define BLOCK 1024
#define VJ_GEMV_ROWS 2
#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"
#endif
'''
q=Path('fuse.hip').read_text()
p+=q[q.index('using namespace'):q.index('#if UP')]
p+='''// Four adjacent lanes share one expert output. Each weight fragment is reused for every assigned token.
'''
p+=q[q.index('struct Acts'):q.index('__device__ __forceinline__ unsigned twice')]
p+=q[q.index('template<unsigned T>'):q.index('extern "C"')]
p+='''#if UP
extern "C" __global__ __launch_bounds__(BLOCK) __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_compact_up(const UpArgs arg) {
    const unsigned work=blockIdx.x;
#else
'''
p+=q[q.index('extern "C"'):q.index('  const unsigned tiles')].replace('void routed(', 'void vj_m5n_compact_down(')
p+='''#endif
  const unsigned tiles=UP?(arg.hs+BLOCK/4-1)/(BLOCK/4):(768/(BLOCK/4));
  const unsigned item=work/tiles,tile=work%tiles;
'''
p+=q[q.index('  if(item>=arg.nitems'):]
p=p.replace('TMAX','M5N_GROUP').replace('twice(', 'e2m1_twice(').replace('EXP_PREFETCH','2').replace(',AUX>',',0>')
p+='#endif\n'
put('vj_m5n_compact.hip',p)
