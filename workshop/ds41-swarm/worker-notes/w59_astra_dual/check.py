from pathlib import Path
import subprocess as sp
import re
files=['tile_pair','tile_k']
base='../repo/build-gpu/hsaco/vj_ds41_sol_dual.hsaco'
def meta(f):
    m=sp.check_output(['/opt/rocm/llvm/bin/llvm-readelf','-n',f],text=True)
    return dict(re.findall(r'\.(\w+):\s+(\S+)',m))
ref=meta(base)
for k in files:
    m=meta(k+'.hsaco')
    for key in ['name','symbol','offset','size','kernarg_segment_size','kernarg_segment_align','wavefront_size','max_flat_workgroup_size']:
        assert m[key]==ref[key],key
    for key in ['private_segment_fixed_size','sgpr_spill_count','vgpr_spill_count']: assert m[key]=='0'
    isa=Path(k+'.isa').read_text()
    assert not re.search('s_bfe_i64|flat_load|v_mul_lo_u32',isa)
    print(k,m['name'],m['size'],m['offset'],m['vgpr_count'],'VGPR; no scratch/spill/flat/mul32/bfe64',flush=True)
# Run projection loop bodies from the candidate sources; intercept half reductions
# to check every pre-reduction lane, not just lane 0.
src='''
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU
#include "vj_ds41_trunk_gemv_b.hip"
#include "vj_ds41_raw_sol.hpp"
#include <cassert>
#include <cstdio>
#include <random>
using namespace vjds41trunk_b;
struct Stage { uint4 lo[160],hi[160]; float scale[160]; int sum[160]; } stage,oracle;
unsigned dual_block(unsigned row,unsigned lane){return (row & 0xffffff)*160+lane;}
uint8_t w[1280*160*16],ws[1280*160*2];
int main(){
 std::mt19937 gen(59);
 for(auto& x:w)x=gen();
 for(int i=0;i<1280*160;++i){ws[i*2]=gen();ws[i*2+1]=0x20+gen()%32;}
 int checks=0;
 for(int trial=0;trial<4;trial++){
 for(int b=0;b<160;++b){
  unsigned u[8],out[8]; int sum=0,sm[8];
  for(auto& v:u){v=trial==0?0:trial==1?0x7f7f7f7f:trial==2?0x81818181:gen();for(int i=0;i<4;i++)sum+=int8_t(v>>(8*i));}
  uint4 l,h;memcpy(&l,u,16);memcpy(&h,u+4,16);
  oracle.lo[b]=tb_perm_x16_for_w4(l);oracle.hi[b]=tb_perm_x16_for_w4(h);oracle.sum[b]=8*sum;
  for(int j=0;j<8;++j){auto mate=u[j^1];out[j]=(j&1)?tb_perm_b32(u[j],mate,0x07050301u):tb_perm_b32(mate,u[j],0x06040200u);
    sm[j]=tb_dot4(0x01010101,mate,tb_dot4(0x01010101,u[j],0));}
  memcpy(stage.lo+b,out,16);memcpy(stage.hi+b,out+4,16);
  stage.sum[b]=8*((sm[0]+sm[2])+(sm[4]+sm[6]));
  stage.scale[b]=oracle.scale[b]=(1+gen()%100)*0.0001f;
 }
 assert(!memcmp(&stage,&oracle,sizeof stage));
 stage.lo[0].x^=1;assert(memcmp(&stage,&oracle,sizeof stage));stage.lo[0].x^=1;
 struct {unsigned grid_a=40,y_a=0,y_b=1;} g;
 for(unsigned group=0;group<56;group++)for(unsigned t=0;t<512;t++){
  const bool kv=group>=40; unsigned pass_count=0;
  auto tb_half_sum=[](float v){return v;};
  auto tb_store_f32=[&](unsigned side,unsigned row,float v){
    assert(side==kv && row==(group%40)*32+pass_count++*16+t/32);
    float r=tb_row_lane<kW4A8>(w,ws,oracle.lo,oracle.hi,oracle.scale,oracle.sum,row*2560,row*320,t&31,160);
    assert(!memcmp(&v,&r,4));checks++;
  };
'''
for k in files:
    s=Path(k+'.hip').read_text()
    body=s[s.index('\n',s.index('const auto w = tb_make_srd')):s.index('    // Nonblocking')]
    body=re.sub(r'        auto words = .*?bit_cast\(uint4, words\);','',body,flags=re.S)
    body=body.replace('if (!lane)','if (true)')
    src+='  {pass_count=0;'+body+'assert(pass_count==2);}\n'
src+=''' } } printf("%d exact lane comparisons, packed stage and corruption control PASS\\n",checks); }
'''
Path('cpu.cpp').write_text(src)
sp.run(['g++','-std=c++17','-O2','-I../repo','-I../repo/ops/kernels','-I../repo/include','cpu.cpp','-o','cpu'],check=True)
sp.run(['./cpu'],check=True)
