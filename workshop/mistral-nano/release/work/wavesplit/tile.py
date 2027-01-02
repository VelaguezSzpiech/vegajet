from pathlib import Path
s=Path('quad.hip').read_text()
i=s.index(' auto xq=');j=s.index('ENTRY(merge64)')
s=s[:i]+''' using XQ=const __attribute__((address_space(4))) uint4*;
 using XD=const __attribute__((address_space(4))) float*;
 auto xq=(XQ)g.xq;
 auto xd=g.xd?(XD)g.xd:(XD)(g.xq+K);
 __shared__ uint4 W[2048];
 __shared__ float D[1024];
 extern __shared__ float tree[];
 for(unsigned j=0;j<step;j+=8){
    unsigned p=j+blockIdx.y*step;
    __syncthreads();
    for(unsigned x=tid;x<(K+1023)/1024*512;x+=blockDim.x){
        unsigned row=(n&~63)+(x%512)/8, kk=16*(p+(x%8))+(x/512)*1024;
        unsigned u=(x&~511)+64*(x%8)+(x%512)/8;
        if(kk<K){
            W[u]=buf<uint4,AUX>(wq,__umul24(row,K)+kk);
            if(!(x&1))D[(x/512)*256+64*((x/2)%4)+(x%512)/8]=vegajet::m5n::fastm::half(buf<uint16_t,AUX>(wd,__umul24(row,K/16)+(kk/32)*2));
        }
    }
    __syncthreads();
    float stack[4][4];
#pragma unroll
    for(unsigned q=0;q<8;q++){
        float sum[4]={};
#pragma unroll 1
        for(unsigned k=16*(p+q);k<K;k+=1024){
            uint4 w=W[(k/1024)*512+q*64+l];float d=D[(k/1024)*256+(q/2)*64+l];
#pragma unroll
            for(unsigned t=0;t<4;t++){
                unsigned m=wave*4+t;
                if(m>=a->m)m=0;
                auto x=xq[(m*qs+k)/16];
                auto scale=xd[(m*ds)/4+k/32];
                sum[t]=fmaf(d*scale,dot16(w,x),sum[t]);
                VJ_SCHED_BARRIER();
            }
        }
#pragma unroll
        for(unsigned t=0;t<4;t++){
           if(q&1)sum[t]+=stack[0][t];
           if(q%4==3)sum[t]+=stack[1][t];
           if(q==7)sum[t]+=stack[2][t];
           stack[q==7?3:q%4==3?2:q%2][t]=sum[t];
        }
    }
    unsigned h=0;
    for(unsigned v=j/8;v&1;v>>=1,h++){
#pragma unroll
        for(unsigned t=0;t<4;t++)stack[3][t]+=tree[(h*4+t)*blockDim.x+tid];
    }
    if(j+8<step){
#pragma unroll
        for(unsigned t=0;t<4;t++)tree[(h*4+t)*blockDim.x+tid]=stack[3][t];
    }else{
#pragma unroll
        for(unsigned t=0;t<4;t++){
            unsigned m=wave*4+t;
            if(m<a->m)tmp[((base*SPLIT+blockIdx.y*(g.wg_end-base))*a->m+m*(g.wg_end-base))*64+n]=stack[3][t];
        }
    }
 }
}
'''+s[j:]
Path('wave.hip').write_text(s)
