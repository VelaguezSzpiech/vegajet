from pathlib import Path
src=Path('../../src/ops/kernels/m5n')
b=(src/'vj_m5n_gemv_m_body.hiph').read_text()
i=b.index('// 1024 columns and more')
j=b.index('// fmv_bf16_wg',i)
seg=b[i:j].replace('buf<uint4, 3>','buf<uint4, CACHE>').replace('buf<uint16_t, 3>','buf<uint16_t, CACHE>').replace('if (K == 512u) return seg512_wg<MM>(seg, wg, rg, m, lds.t512);','')
seg=seg.replace('const uint32_t K = seg.cols;', 'const uint32_t K = FIXED?3072:seg.cols;')
seg=seg.replace('uint64_t(lr) * y_stride', '__umul24(lr,y_stride)')
seg=seg.replace('    if (seg.flags & kSegQ8Out) {','    if (false && (seg.flags & kSegQ8Out)) {')
seg=seg.replace('wave, seg.flags,','wave, 0u,')
b=b[:i]+seg+b[j:]
b=b.replace('uint64_t(lr) * y_stride','__umul24(lr,y_stride)')
Path('gridbody.hiph').write_text(b)
a=Path('adj.hip').read_text()
a=a[:a.index('    constexpr unsigned K=3072')]
a=a.replace('#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"','#include "gridbody.hiph"')
a=a.replace('float4 router[8*64];','SetLds<MM> act;float4 router[8*64];')
a=a.replace('const auto& g = *(const FastSeg*)&a->seg[i];','FastSeg g = *(const FastSeg*)&a->seg[i];')
a+='''    unsigned groups=(a->m+MM-1)/MM;
    unsigned order=blockIdx.x-base;
    const unsigned ng=g.rows/8;
    unsigned n=order/groups, first=order%groups*MM;
    unsigned m=min(a->m-first,unsigned(MM));
    g.xq+=first*(g.xd?g.cols:g.cols+g.cols/8);
    if(g.xd)g.xd+=first*(g.cols/32);
    g.y+=first*g.y_stride;
    g.flags=0;
    seg_wg<MM>(g,n,2,m,L.act);
}
'''
a=a.replace('SetLds<MM>', 'SetLds<WIDTH>').replace('(a->m+MM-1)/MM','(a->m+WIDTH-1)/WIDTH').replace('groups*MM','groups*WIDTH').replace('unsigned(MM)','unsigned(WIDTH)').replace('seg_wg<MM>','seg_wg<WIDTH>')
a=a.replace('    const unsigned ng=g.rows/8;','')
Path('grid.hip').write_text(a)
