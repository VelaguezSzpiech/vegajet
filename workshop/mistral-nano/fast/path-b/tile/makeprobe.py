from pathlib import Path
src=Path('../../retired/tests/m5n_once/probe.hip').read_text()
s='''// SPDX-License-Identifier: AGPL-3.0-only
// Compare actual production .co files on captured inputs and poisoned outputs.
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
#include "fixture.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <string>
using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;
'''+src[src.index('using namespace fixture;'):src.index('static void run')]
s+=Path('../../joint/open4/prefix.h').read_text().replace('R=512,m=ONCE_M;', 'R=512; unsigned m;').replace('GemvSetFastKA& a) {','GemvSetFastKA& a):m(a.m) {')
s+='''
struct Arm {
 hipModule_t mod{};
 hipFunction_t code{},red{};
 unsigned nt,lds;
 bool packed,reduce;
 Arm(char** args):nt(atoi(args[2])),lds(atoi(args[3])),packed(atoi(args[4])),reduce(!packed){
    HIP_OK(hipModuleLoad(&mod,args[0]));
    HIP_OK(hipModuleGetFunction(&code,mod,args[1]));
    if(reduce)HIP_OK(hipModuleGetFunction(&red,mod,"collapse"));
 }
 void launch(GemvSetFastKA& stock,GemvSetFastKA& candidate,unsigned grid,unsigned redgrid,unsigned tiles){
   void* a[]={packed ? &candidate : &stock};
   HIP_OK(hipModuleLaunchKernel(code,packed ? tiles : grid,1,1,nt,1,1,lds,nullptr,a,nullptr));
   if (reduce)HIP_OK(hipModuleLaunchKernel(red,redgrid,stock.m,1,256,1,1,0,nullptr,a,nullptr));
 }
 ~Arm(){HIP_OK(hipModuleUnload(mod));}
};
'''
s+=src[src.index('static void run'):src.index('int main')]
s=s.replace('unsigned small) {\n    constexpr unsigned m=ONCE_M;','unsigned small,unsigned m,bool open,Arm& ctrl,Arm& cand) {')
s=s.replace('unsigned first=0,grid=0,red=0;', '''std::unique_ptr<Open> op;
    if(open)op=std::make_unique<Open>(f,host_x,stock);
    const unsigned prefix=stock.gate_wgs+stock.router_wgs;
    unsigned first=0,grid=prefix,red=0;''')
s=s.replace('s==4?H4:4','s==4?(m==12?6:m==10?5:m>=8?4:2):4')
s=s.replace('unsigned tiles=0','unsigned tiles=prefix')
s=s.replace('int poison=next?0x55:0xaa;', 'int poison=next?0x55:0xaa; if(op)op->poison(poison);')
s=s[:s.index('            if(next) {')]+'''            (next ? cand : ctrl).launch(stock,candidate,grid,red,tiles);
'''+s[s.index('#ifndef PROBE_ONLY',s.index('            if(next) {')):]
s=s.replace('HIP_OK(hipDeviceSynchronize());','HIP_OK(hipDeviceSynchronize());if(op)op->check(poison);')
s=s.replace('CPU/stock/once+guards','CPU/control/new+guards')
s+=src[src.index('int main'):].replace('argc!=5','argc!=17').replace('Data f(argv[1]); run(f,s,cold,!std::strcmp(argv[3],"route"),n);','''unsigned m=atoi(argv[5]);bool open=atoi(argv[6]);
    assert(m>=2 && m<=12);
    Data f(argv[1]); Arm ctrl(argv+7),cand(argv+12);
    run(f,s,cold,!std::strcmp(argv[3],"route"),n,m,open,ctrl,cand);''')
Path('probe.hip').write_text(s)
s=s.replace('bool open','unsigned open').replace('void check(int z)', 'void check(int z,unsigned open)').replace('op->check(poison);','op->check(poison,open);')
s=s.replace('auto& src=(dst==gate?g:y);', 'if((dst==gate&&open==3)||(dst==router&&open==2))continue;\n            auto& src=(dst==gate?g:y);')
s=s.replace('const unsigned prefix=stock.gate_wgs+stock.router_wgs;', '''if(open==2)stock.router_wgs=0;
    if(open==3)stock.gate_wgs=0;
    const unsigned prefix=stock.gate_wgs+stock.router_wgs;''')
s=s.replace('candidate=stock; unsigned tiles=prefix;', '''candidate=stock;
    if(cand.nt==512) {
        assert((stock.gate_wgs|stock.router_wgs)%2==0);
        candidate.gate_wgs>>=1;candidate.router_wgs>>=1;
    }
    unsigned tiles=candidate.gate_wgs+candidate.router_wgs;''')
s=s.replace('if (cold && s==4) dims.push_back(768);','''if (cold && s==4) dims.push_back(768);
    if(cold&&open==3)dims={768,384,384,384,1536};
    if(cold&&open==0)dims={4096};''')
s=s.replace('if(cold&&open==0)dims={4096};','if(cold&&open==0&&s==8)dims={4096};')
Path('probe.hip').write_text(s)
s=s.replace('{768,384,384,384,1536}', '{1536,256,256,128,768}')
s=s.replace('s==4?(m==12?6:m==10?5:m>=8?4:2):4;', 's==4?(m>=8?(m==12?6:m==10?5:4):2):open==3?(m<8?2:m%4==0?4:6):(open==0&&m>=8&&m<=10?5:4);')
Path('probe.hip').write_text(s)
