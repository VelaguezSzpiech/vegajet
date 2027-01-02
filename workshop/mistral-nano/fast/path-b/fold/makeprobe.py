from pathlib import Path
src=Path('../../joint/slim/tests/probe.hip').read_text()
s='''// SPDX-License-Identifier: AGPL-3.0-only
// Module A/B using the shipped packed tiles and canonical scalar oracle.
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
#include "fixture.hpp"
using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;
'''+src[src.index('#define HIP_OK'):]
s=s.replace('unsigned small){','unsigned small,unsigned m,const char* dir,const char* cand){')
s=s.replace('constexpr unsigned m=SLIM_M, pad=G, s=4;','constexpr unsigned pad=G,s=4;')
s=s.replace('m<=10?4:6;','m<=10?4:5;')
s=s.replace('    Projection p(f,m,k,n);', '''    char path[512];
    snprintf(path,sizeof(path),"%s/long20_b%u.co",dir,18+h*4);
    hipModule_t inc,trial;
    hipFunction_t base,reduce,fold;
    HIP_OK(hipModuleLoad(&inc,path));
    HIP_OK(hipModuleGetFunction(&base,inc,"tile2d"));
    HIP_OK(hipModuleGetFunction(&reduce,inc,"collapse"));
    HIP_OK(hipModuleLoad(&trial,cand));
    HIP_OK(hipModuleGetFunction(&fold,trial,"fold_down"));
    Projection p(f,m,k,n);''')
s=s[:s.index('            if(next) slim_down4')]+'''            void* args[]={&stock};
            if(next) HIP_OK(hipModuleLaunchKernel(fold,2*tiles,1,1,256,1,1,((m+1)>>1)*1024,nullptr,args,nullptr));
            else {
                HIP_OK(hipModuleLaunchKernel(base,grid,1,1,256,1,1,0,nullptr,args,nullptr));
                HIP_OK(hipModuleLaunchKernel(reduce,red,m,1,256,1,1,0,nullptr,args,nullptr));
            }
'''+s[s.index('#ifndef PROBE_ONLY',s.index('            if(next) slim_down4')):]
s=s.replace('stock/slim','stock/fold').replace('argc!=5','argc!=8').replace('run(f,k,cold,n);','run(f,k,cold,n,std::atoi(argv[5]),argv[6],argv[7]);')
Path('probe.hip').write_text(s)
