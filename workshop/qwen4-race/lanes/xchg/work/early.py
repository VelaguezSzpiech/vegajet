# Build a standalone proof, no engine hooks. One release per group at the end of each 8-chat tile.
# Use the actual projection code and the same checksum routine as the split sender.
from pathlib import Path
import os
O=Path(os.environ['TMPDIR']); s=Path('src/ops/kernels/q4/vj_q4_gemv.hip').read_text(); p=Path('work/tiles.cpp').read_text()
a=s.index('    static_assert(W >= 8u',s.index('void row_pairs(')); b=s.index('\n    }\n}',a); body=s[a:b]
assert '2u*W' in body
body=body.replace('const uint32_t ra = r < seg.rows ? r : 0u, rb = r+1u < seg.rows ? r+1u : 0u;', '''auto index=[&](unsigned i){return (stripe<<6)+(i&63)+((i&192)<<3);};
    const uint32_t ra=index(r),rb=index(r+1);''').replace('row < seg.rows','row < 256').replace('tok*seg.y_stride+row','tok*seg.y_stride+index(row)')
h='''
#ifdef __HIP_DEVICE_COMPILE__
#include "ops/kernels/q4/vj_q4_xchg.hip"
#endif
extern "C" __global__ __launch_bounds__(576) void early9(const GemvKA a,uint32_t* done,uint64_t* tx) {
#ifdef __HIP_DEVICE_COMPILE__
    constexpr unsigned W=9; constexpr bool Full=false;
    const GemvSeg seg{a.wq,a.wd,a.y,a.rows,a.y_stride,a.fmt,a.flags,0,a.rg};
    const unsigned stripe=blockIdx.x/15,wg=blockIdx.x%15;
    const unsigned cols=a.cols,xs=a.x_stride,M=a.M;
    const uint64_t xq=a.xq,xd=a.xd;
    __shared__ unsigned leader;
'''+body+'''
        __threadfence();
        __syncthreads();
        if (tid==0) leader=(__atomic_fetch_add(done+stripe+t,1u,__ATOMIC_ACQ_REL)==14);
        __syncthreads();
        if (leader && wave<8 && t+wave<M) {
            __threadfence();
            unsigned row=t+wave;
            const float* src=VJ_GLOBAL_PTR(const float,seg.y)+row*kD+64*stripe+lane;
            uint64_t mine=split_ar::pack4(src);
            uint64_t ck=split_ar::stamp(mine,lane,777);
            split_ar::put(tx+row*1024+(stripe/4)*512,64*(stripe%4)+lane,mine,ck);
        }
    }
#endif
}
'''
p=p[:p.index('extern "C" __global__ __launch_bounds__(512)')]+h+p[p.index('template<class T> uint64_t up'):]
p=p[:p.index(' k.y=up(y)')]+'''
 k.y=up(y);uint64_t tx=up(std::vector<uint64_t>(M*1024));uint64_t done=up(std::vector<unsigned>(M+8));
 early9<<<120,576>>>(k,(unsigned*)done,(uint64_t*)tx);
 if(hipDeviceSynchronize() || hipMemcpy(y.data(),(void*)k.y,y.size()*4,hipMemcpyDeviceToHost))return 5;
 if(memcmp(y.data(),ref.data(),y.size()*4))return 6;
 std::vector<uint64_t> wire(M*1024);
 if(hipMemcpy(wire.data(),(void*)tx,wire.size()*8,hipMemcpyDeviceToHost))return 7;
 for(unsigned m=0;m<M;m++)for(unsigned j=0;j<512;j++){
   auto got=wire[m*1024+(j/256)*512+(j%256)];
   for(int i=0;i<4;i++) {
     _Float16 f=_Float16(y[m*kD+j+512*i]);unsigned short want;memcpy(&want,&f,2);
     if(uint16_t(got>>(i*16))!=want)return 8;
   }
 }
 printf("PASS early9 M=%u projection and sent payload bit equal\\n",M);
}
'''
(O/'early.cpp').write_text(p)
