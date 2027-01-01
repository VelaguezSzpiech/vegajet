from pathlib import Path
src=Path('/srv/dev/projects/m5n-fast/tests/m5n_once/probe.hip').read_text()
o='''// SPDX-License-Identifier: AGPL-3.0-only
// Project an actual Q8 activation subset through the baseline and fused kernels.
#include "ops/kernels/m5n/vj_m5n_slim_down.hip"
#include "fixture.hpp"
#define GENERIC 1
#define SPLIT_K 4
'''
for r in (3,4,6):
    o+=f'''#define ROWS {r}
#define tile2d base{r}
#define collapse reduce{r}
#include "ops/kernels/m5n/vj_m5n_strip.hip"
#undef tile2d
#undef collapse
#undef ROWS
'''
o+='''#undef GENERIC
#undef SPLIT_K
'''
o+=src[src.index('#define HIP_OK'):src.index('static void run')]
o+='''
static void run(const fixture::Data& f,unsigned k,bool cold,unsigned small){
    using namespace slim;
    constexpr unsigned m=SLIM_M, pad=G, s=4;
    const unsigned n=cold?D:small;
    const unsigned h=k==512?(m<=8?3:6):k==1536?4:k==4096?(m==12?6:4):m<=4?3:m<=10?4:6;
    Projection p(f,m,k,n);
    auto* wq=device(p.w.size(),p.w.data()); auto* wd=device(p.wd.size(),p.wd.data());
    auto* xq=device(p.x.size(),p.x.data()); auto* xd=device(p.xd.size(),p.xd.data());
    auto expected=p.expect; std::vector<float> got(expected.size());
    auto* y=device<float>(expected.size()); auto* scratch=device<float>(s*m*D+2*pad);
    GemvSetFastKA stock{};
    stock.m=m;stock.nseg=1;stock.rg=2;
    auto& g=stock.seg[0];g.wq=wq;g.wd=wd;g.xq=xq;g.xd=xd;
    g.rows=D;g.cols=k;g.y_stride=D;g.y=y+pad;g.y_xd=scratch+pad;
    const unsigned tiles=n/64,grid=tiles*((m+h-1)/h),red=(n+255)/256;
    g.wg_end=grid;g.y_q_cols=red;
'''
o+=src[src.index('#ifndef PROBE_ONLY\n    constexpr unsigned words'):src.index('            HIP_OK(hipMemset(y,poison')]
o+='''
            std::fill(got.begin(),got.end(),-12345.25f);
            HIP_OK(hipMemcpy(y,got.data(),got.size()*4,hipMemcpyHostToDevice));
            HIP_OK(hipMemset(scratch,0xff,(s*m*D+2*pad)*4));
'''
o+=src[src.index('#ifndef PROBE_ONLY\n            scrub'):src.index('            if(next) {')]
o+='''
            if(next) slim_down4<<<tiles,256,256*m*4>>>(stock);
            else if(h==3){base3<<<grid,256>>>(stock); reduce3<<<dim3(red,m),256>>>(stock);}
            else if(h==4){base4<<<grid,256>>>(stock); reduce4<<<dim3(red,m),256>>>(stock);}
            else {base6<<<grid,256>>>(stock); reduce6<<<dim3(red,m),256>>>(stock);}
'''
o+=src[src.index('#ifndef PROBE_ONLY\n            HIP_OK(hipEventRecord(stop)'):src.index('    unsigned s=std::atoi')].replace('pad+s*m*n','pad+s*m*D').replace('M=%u N=%u S=%u route=%d CPU/stock/once+guards exact",m,n,s,use_route','M=%u N=%u K=%u R=%u CPU/stock/slim+guards exact",m,n,k,h').replace('HIP_OK(hipFree(xq));','HIP_OK(hipFree(xq)); HIP_OK(hipFree(xd));').replace('int poison=next?0x55:0xaa;','')
o+='''
    unsigned k=std::atoi(argv[2]),n=std::atoi(argv[4]);
    if(n%256 || n==0 || n>3072 || std::strcmp(argv[3],"real"))return 2;
    fixture::Data f(argv[1]); run(f,k,cold,n);
}
'''
# In simulator grids allocate enough results to cover the full 256-thread collapse.
Path('tests/probe.hip').write_text(o)
