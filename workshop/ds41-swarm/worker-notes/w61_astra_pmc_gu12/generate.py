from pathlib import Path
D=Path('../repo/ops/kernels')
a=(D/'vj_ds41_verify_gu_m12_compact.hip').read_text()
b=(D/'vj_ds41_verify_pmc_gu12.hiph').read_text()
head=a[:a.index('struct Tile')].replace('[xb / blocks][xb % blocks]', '[(blockIdx.x-1)/20][((blockIdx.x-1)%20)*8+tid/32]')
head+='''
VJ_V_DEV unsigned mul24(unsigned a, unsigned b) {
    unsigned c;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(c) : "v"(a), "s"(b));
    return c;
}
struct Tile {
#if BANK
    uint4 lo[5][32], hi[5][32];
    uint2 ss[5][32];
#endif
    float y[2][width][32];
};
static_assert(sizeof(Tile)<= 10752 && blocks==160 && sizeof(v3::Q8Block)==48);
'''+a[a.index('VJ_V_DEV unsigned tid_now'):a.index('#ifdef VJ_VERIFY_PMC\n#include "vj_ds41_verify_pmc_gu12')]+b[b.index('VJ_V_DEV uint4 expand'):b.index('VJ_V_DEV void project')]
end=a[a.index('VJ_V_DEV void run'):].replace('m * 7 + slot) * kVerifyOutBlocks','mul24(m,7) + slot) * kVerifyOutBlocks').replace('(mul24(m,7) + slot) * kVerifyOutBlocks','mul24(mul24(m,7) + slot,kVerifyOutBlocks)').replace('amdgpu_num_vgpr(48)','amdgpu_num_vgpr(40)')
single=b[b.index('VJ_V_DEV void sparse'):b.index('    if (l < 32)')]+'''
    if (l < 160) {
        const auto src = make_srd(a.scratch + offsetof(Scratch, x) + m * blocks * sizeof(v3::Q8Block));
        const unsigned addr = mul24(l,48);
        auto lo=ld_b128<0>(src,addr), hi=ld_b128<0>(src,addr+16), ss=ld_b128<0>(src,addr+32);
        x.lo[l/32][l%32]=lo; x.hi[l/32][l%32]=hi; x.ss[l/32][l%32]={ss.x,ss.y};
    }
'''+b[b.index('    __syncthreads();\n    const auto gate'):].replace('(ob * 32 + row) * blocks * 14','mul24(ob * 32 + row, blocks * 14)').replace('off + b * 12','off + mul24(lane,12) + k*384')
for name,bank in [('bank',1),('stream',0),('fused',1)]:
    body=Path('project.inc').read_text()+(single if bank else Path('stream.inc').read_text())
    if name=='fused':
        body=body[:body.index('    const auto gate = make_srd')]+Path('fused.inc').read_text()
        end=end.replace('else project(a,','else if(i && __popc(own)==2) few(a,e,own,ob,x);\n        else project(a,')
    Path(name+'.hip').write_text(head.replace('#define VJ_VERIFY_HELPERS_ONLY',f'#define BANK {bank}\n#define VJ_VERIFY_HELPERS_ONLY')+body+end)
