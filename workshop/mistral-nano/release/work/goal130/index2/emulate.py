"""Use project wave64/barrier emulator on the same score_rows kernel body."""
from pathlib import Path
src=Path('score.hip').read_text()
base=Path('bench.cpp').read_text().split('struct Variant')[0]
code=base+'''
#define M5N_EMU 1
#include "ops/kernels/m5n/m5n_dev.hiph"
using namespace m5n;
struct RowAt{u pos,lane;};
inline RowAt row_at(const vm::LaneRows& r,u t) {u v=r.row[t];return {v&vm::kPositionMask,v>>vm::kPositionBits};}
inline uint4 load_u4(const byte* p,u i){uint4 v;std::memcpy(&v,p+i*16,16);return v;}
inline uint4 make_uint4(u a,u b,u c,u d){return uint4{a,b,c,d};}
inline u __umul24(u a,u b){assert(a<(1u<<24)&&b<(1u<<24));return a*b;}
inline float __int_as_float(int x){return std::bit_cast<float>(x);}
'''
body=src[src.index('using namespace vegajet::m5n;'):]
body=body.replace('extern "C" __global__ __launch_bounds__(block)','').replace('__attribute__((amdgpu_num_vgpr(48))) void vj_m5n_packed_score(const IdxScoreLanesKA){','void apply(const IdxScoreLanesKA& arg){')
body=body.replace('const auto* k=(const __attribute__((address_space(4))) IdxScoreLanesKA*)__builtin_amdgcn_kernarg_segment_ptr();','const auto* k=&arg;')
body=body.replace('asm volatile("" : "+v"(dot[p][0]),"+v"(dot[p][1]),"+v"(dot[p][2]),"+v"(dot[p][3]) :: "memory");','(void)0;')
assert 'asm volatile' not in body and '__builtin_amdgcn' not in body
for split,keys in ((1,128),(2,64),(4,64)):
 code+=f'namespace emu{split} {{\n#define SCORE_KEYS {keys}\n#define SCORE_SPLIT {split}\n'+body+'\n#undef SCORE_KEYS\n#undef SCORE_SPLIT\n}\n'
code+='''
int main(int argc,char**argv){
 Input in(argc==2?argv[1]:nullptr);
 for(u m:{15,20,30}){
  Sample sm(in,m);
  words data(m*(co+k)+128,0xbeeffeedu);
  u* dst=data.data()+64;
  std::copy(sm.ids.begin(),sm.ids.end(),dst+m*co);
  const words clean=data;
  for(u split:{1,2,4}){
   unsigned span=split==1?128:64;
   auto fn=split==1?emu1::apply:split==2?emu2::apply:emu4::apply;
   unsigned total=0;
   for(u f:{0,1}){
    u n=f?fi:co;
    vm::IdxScoreLanesKA a{{in.x.data(),sm.q.data(),sm.iw.data(),(float*)dst,f,n},sm.rows};
    for(u g:{0u,4u,5u,9u}){
     u first=f?(sm.rows.run[g]&255):g;
     u begin=f?first:sm.rows.run[g]&255;
     u count=f?1:sm.rows.run[g]>>8;
     u cutoff=(sm.rows.row[begin]&vm::kPositionMask)/8/span;
     for(u y:{0u,f?1u:cutoff,n/span-1}){
      emu::launch(1,1,1,span*split,[&](){
       emu::g_bid={first,y,0};
       fn(a);
      });
      for(u p=0;p<count;++p)for(u i=0;i<span;++i){
       u at=(begin+p)*n+y*span+i;
       u ref=(f?sm.fine:sm.coarse)[at];
       if(dst[at]!=ref){
        fprintf(stderr,"mismatch M%u split%u f%u g%u row%u key%u got%08x expected%08x\\n",m,split,f,g,begin+p,y*span+i,dst[at],ref);
        return 1;
       }
       dst[at]=0xbeeffeedu;
       ++total;
      }
     }
    }
   }
   if(data!=clean)die("out-of-tile write");
   printf("EMU PASS M%u split%u exact=%u\\n",m,split,total);
   fflush(stdout);
  }
 }
}
'''
Path('emulated.cpp').write_text(code)
