// SPDX-License-Identifier: AGPL-3.0-only
#include <cstring>
#define Q4_EMU
#define VJ_Q4_LONG_QSA 1
#include "ops/kernels/q4/vj_q4_lastkv.hip"
#include <vector>
#include <cstdlib>
#include <iostream>
using namespace vegajet::q4;
static uint64_t A(const void* p){return uintptr_t(p);}
int main(){
 constexpr unsigned max=250004, sid=1, pos=250001, budget=4, block=400;
 std::vector<float> z(16*512*128,0), mix(512*512,0),scores(kDenseScoreStride,-1),q(512,0),qd(8,-999);
 std::vector<int8_t> qq(256,0);std::vector<int> qs(8,-1234);
 std::vector<uint8_t> ownk(2*lk::rows*kPackKey),ownv(2*lk::rows*kPackValue);
 auto* dk=(uint8_t*)std::calloc(size_t(4)*max,kPackKey);
 auto* dv=(uint8_t*)std::calloc(size_t(4)*max,kPackValue); if(!dv||!dk)return 3;
 for(int i=0;i<256;++i) mix[(i+256)*512+256+i]=1;
 auto setv=[](uint8_t* v,unsigned nib){std::memset(v,nib*17,128);for(int c=0;c<8;++c){v[128+2*c]=0;v[129+2*c]=0x3c;}};
 for(unsigned k=block*4;k<block*4+4;++k){setv(dv+((sid*max+k)*2+0)*kPackValue,1);setv(dv+((sid*max+k)*2+1)*kPackValue,3);}
 for(unsigned k=pos-1;k<=pos;++k)setv(ownv.data()+(sid*lk::rows+lk::sink+(k-lk::sink)%lk::ring)*kPackValue,2);
 LastKVStep s{};auto& a=s.attn;a.q_head0=8;a.q_heads=1;a.kv0=1;a.kv_n=1;a.M=1;a.idx_budget=budget;a.max_seq=max;
 a.q_gate=A(q.data());a.seq_ids=A(&sid);a.positions=A(&pos);a.top_blocks=A(&block);a.k_cache=A(ownk.data());a.v_cache=A(ownv.data());a.out_xq=A(qq.data());a.out_xd=A(qd.data());a.out_xs=A(qs.data());
 auto& w=s.w;w.dk=dk;w.dv=dv;w.mv=mix.data();w.nope=w.ra=w.rb=w.qw1=w.qw3=w.qw2=w.ow1=w.owq=w.ow2=z.data();w.scores=scores.data();
 emu::launch(1,1,1,128,[&]{vj_lastkv_step(s);});
 std::cout<<"dense scores="<<scores[0]<<","<<scores[5]<<" out="<<int(qq[0])*qd[0]<<","<<int(qq[255])*qd[7]<<" expected=1.33333\n";
 for(unsigned i=0;i<256;++i)if(std::abs(qq[i]*qd[i/32]-4.0/3)>0.0001){std::cout<<"bad i="<<i<<"\n";return 1;}
 return 0;
}
