from pathlib import Path
src=Path('adj.hip').read_text()
s=src.replace('ROWS by four','ROWS by one').replace('No cross-lane sum.', 'SPLIT_K partial rows, complete block ownership.')
s=s.replace('unsigned nr=wave/groups,m0=(wave%groups)*R;', '''unsigned nr=wave/groups,m0=(wave%groups)*R;
    unsigned split=nr%SPLIT_K;
    nr/=SPLIT_K;
    constexpr unsigned chunks=96/SPLIT_K;
    const unsigned start=split*chunks;
''')
s=s.replace('auto b0=load(0);','auto b0=load(start);').replace('for(unsigned u=0;u<95;u++)','for(unsigned u=start;u<start+chunks-1;u++)').replace('dot(b0,95);','dot(b0,start+chunks-1);').replace('for(unsigned u=0;u<96;u++)','for(unsigned u=start;u<start+chunks;u++)')
s=s.replace('g.y[(from+r)*g.y_stride+n0+l+j*64]','g.y_xd[(split*m+from+r)*g.rows+n0+l+j*64]')
s+='''
extern "C" __global__ __launch_bounds__(256, 5) __attribute__((amdgpu_num_vgpr(48))) void collapse(const GemvSetFastKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetFastKA*)__builtin_amdgcn_kernarg_segment_ptr();
    unsigned b=blockIdx.x;
    unsigned i=0,base=0;
    while (i+1<a->nseg && b>=a->seg[i].y_q_cols)base=a->seg[i++].y_q_cols;
    const auto& g=*(const FastSeg*)&a->seg[i];
    unsigned idx=(b-base)*256+threadIdx.x;
    unsigned stride=g.rows*a->m;
    if(idx>=stride)return;
    const auto src=make_srd(g.y_xd,SPLIT_K*stride*4);
    float v[SPLIT_K];
#pragma unroll
    for(unsigned j=0;j<SPLIT_K;++j)v[j]=buf<float>(src,idx*4,j*stride*4);
#pragma unroll
    for(unsigned r=SPLIT_K/2;r;r>>=1){
#pragma unroll
        for(unsigned j=0;j<r;++j)v[j]+=v[j+r];
    }
    g.y[idx]=v[0];
}
'''
Path('spart.hip').write_text(s)
Path('spartabi').write_text('tile2d=640\ncollapse=640\n')
import json,re
grid=dict(ROWS=[4,5,6],SPLIT_K=[4,8],PIPE=[0,1],TWODOT=[0],RB=[8],LOW=[1],COLS=[1])
Path('tspart').write_text(re.sub(r"--grid '[^']+'", "--grid '"+json.dumps(grid,separators=(',',':'))+"'",Path('tadj').read_text().replace('adj.hip','spart.hip').replace('tileabi','spartabi').replace('--jobs 3','--jobs 2')))
