from pathlib import Path
src=Path('adj.hip').read_text()
s=src[:src.index('    constexpr unsigned K=3072')]
s=s.replace('// Each lane owns ROWS by four outputs. The two Q8 planes are packed in K-major order.','// Native Q8 layout, four or eight partial K sums in adjacent lanes.').replace('// No cross-lane sum. Each scaled dot is a complete 32-element Q8 block.','// Reduce the partial tile with DPP, retaining the native projection layout.')
s+='''
    constexpr unsigned S=SPLIT_K,R=ROWS,W=64/S;
    unsigned t=threadIdx.x,l=t&63, w=VJ_UNIFORM(t>>6);
    const unsigned m=a->m,ng=(m+R-1)/R;
    unsigned wave=4*(blockIdx.x-base)+w, group=wave/ng, start=(wave%ng)*R;
    if(group*W>=g.rows)return;
    const unsigned from=min(m-R,start);
    const unsigned n=group*W+l/S;
    const unsigned k=l%S;
    const unsigned K=GENERIC?g.cols:3072u,nb=K/32;
    const bool separate=GENERIC;
    const unsigned qs=separate?K:K+K/8,ds=separate?K/8:qs;
    auto wq=make_srd(g.wq,g.rows*K),wd=make_srd(g.wd,g.rows*K/16);
    auto xq=make_srd(g.xq,qs*m);
    auto xd=make_srd(separate?(const void*)g.xd:g.xq+K,ds*m);
    const unsigned wk=__umul24(n,nb)+k;
    float acc[R]={};
#pragma unroll 1
    for(unsigned u=0;u<nb;u+=S){
        auto lo=buf<uint4,0>(wq,wk*32,u*32);
        auto hi=buf<uint4,0>(wq,wk*32+16,u*32);
        auto d=buf<uint16_t,0>(wd,wk*2,u*2);
        float dw=vegajet::m5n::fastm::half(d);
        VJ_SCHED_BARRIER();
#pragma unroll
        for(unsigned j=0;j<R;++j){
            auto a0=buf<uint4>(xq,k*32,(j+from)*qs+u*32);
            auto a1=buf<uint4>(xq,k*32+16,(j+from)*qs+u*32);
            auto dx=buf<float>(xd,k*4,(j+from)*ds+u*4);
            int p=dot4(lo.w,a0.w,dot4(lo.z,a0.z,dot4(lo.y,a0.y,dot4(lo.x,a0.x,0))));
            int q=dot4(hi.w,a1.w,dot4(hi.z,a1.z,dot4(hi.y,a1.y,dot4(hi.x,a1.x,p))));
            float v=fmaf(float(q),dw*dx,acc[j]);
            if(!GENERIC||u+k<nb)acc[j]=v;
            if((j+1)%ILP==0)VJ_SCHED_BARRIER();
        }
        VJ_SCHED_BARRIER();
    }
#pragma unroll
    for(unsigned j=0;j<R;++j){
        auto v=acc[j];
        v+=vjred::lane_xor<1>(v);
        v+=vjred::lane_xor<2>(v);
        if constexpr (S==8)v+=vjred::lane_xor<4>(v);
        if(k==0&&from+j>=start&&n<g.rows)g.y[(from+j)*g.y_stride+n]=v;
    }
}
'''
Path('native.hip').write_text(s)
import re,json
grid=dict(GENERIC=[0,1],ROWS=[4,5,6],SPLIT_K=[4,8],ILP=[2,3],RB=[8])
Path('tnative').write_text(re.sub(r"--grid '[^']+'", "--grid '"+json.dumps(grid,separators=(',',':'))+"'",Path('tadj').read_text().replace('adj.hip','native.hip').replace('--jobs 3','--jobs 4')))
