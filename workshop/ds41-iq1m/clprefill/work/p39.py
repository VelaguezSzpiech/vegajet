"""Second part: BF16 read once for 32 tokens (bit 8000) and Down with two rows per lane (bit 200). Applied to stg after pre38 is built."""
import re
def one(t,a,b,n=1):
    assert t.count(a)==n,(a[:90],t.count(a));return t.replace(a,b)
import shutil;shutil.copy('sh/share3.hip','stg/ops/kernels/vj_ds41_iq1m_tile_share.hip');shutil.copy('pr/down2.hip','stg/ops/kernels/vj_ds41_iq1m_tile_down.hip')
ty={'iq1s':19,'iq1m':29,'q1_0':41}
f='stg/cmake/hsaco_manifest.cmake';t=open(f).read();a=re.search(r'^.*NAME vj_ds41_tile_q5k_dn_s64 .*\n',t,re.M)
s='vj_hsaco_register(NAME vj_ds41_tile_bf16_5120_s32 SRC ops/kernels/vj_ds41_iq1m_tile_share.hip LANE ds41_step0 FLAGS -DVJ_TG_TYPE=30 -DVJ_TS_ROWS=1 -DVJ_TS_K=8 -DVJ_TG_XS=5136 -DVJ_TG_NAME=vj_ds41_tile_bf16_5120_s32)\n'
for n,y in ty.items():
    for j in(16,8): s+=f'vj_hsaco_register(NAME vj_ds41_tile_dn_{n}_k{j}_r2 SRC ops/kernels/vj_ds41_iq1m_tile_down.hip LANE ds41_step0 FLAGS -DVJ_TG_TYPE={y} -DVJ_TP_JOB={j} -DVJ_TG_NAME=vj_ds41_tile_dn_{n}_k{j}_r2)\n'
t=t[:a.end()]+s+t[a.end():];open(f,'w').write(t)
f='stg/ops/kernels/hsaco_gates.txt';t=open(f).read();t=one(t,'vj_ds41_tile_q5k_dn_s64 tiled\n','vj_ds41_tile_q5k_dn_s64 tiled\nvj_ds41_tile_bf16_5120_s32 tiled\n'+''.join(f'vj_ds41_tile_dn_{n}_k{j}_r2 tiled\n' for n in ty for j in(16,8)));open(f,'w').write(t)
f='stg/core/kernarg_pointers.inc';L=open(f).read().split('\n');new=['{"vj_ds41_tile_bf16_5120_s32", 64u, 0x7ull},']+[f'{{"vj_ds41_tile_dn_{n}_k{j}_r2", 32u, 0x7ull}},' for n in ty for j in(16,8)]
i=[k for k,l in enumerate(L) if l.startswith('{"')];body=sorted(L[i[0]:i[-1]+1]+new);assert sorted(L[i[0]:i[-1]+1])==L[i[0]:i[-1]+1],'table not sorted';open(f,'w').write('\n'.join(L[:i[0]]+body+L[i[-1]+1:]))
f='stg/core/ds41_iq1m_tile.hpp';t=open(f).read()
t=one(t,'"q5k_gu_s64","q5k_dn_s64"','"q5k_gu_s64","q5k_dn_s64","bf16_5120_s32",'+','.join(f'"dn_{n}_k{j}_r2"' for n in ty for j in(16,8)))
t=one(t,'uint64_t pair_launches=0,share_launches=0; bool share=false;','uint64_t pair_launches=0,share_launches=0,bf_launches=0; bool share=false,bf_share=false; // bf_share: BF16 weights read once for 32 tokens')
t=one(t,'        const bool eight=bf_eight','''        if (bf_share && !std::strcmp(name,"bf16_5120") && gz==1) {
            vegajet::ds41_iq1m_tile::DenseShareArgs s{w,x,y,0,nr,nc,ys,0,0,t/16,vegajet::ds41_iq1m_tile::kMagic,0}; ++bf_launches;
            return launch(b,r,"vj_ds41_tile_bf16_5120_s32",(nr+63)/64,(t+31)/32,1,256,s,wait);
        }
        const bool eight=bf_eight''')
t=one(t,'        const bool far=ahead>1 && K>=8 && name!="dn_q5k_k16";','''        // Two rows of Down per lane for 8 tokens: every scalar input is used twice.
        if (pair_rows && K>=8 && (name.rfind("dn_iq1s",0)==0 || name.rfind("dn_iq1m",0)==0 || name.rfind("dn_q1_0",0)==0)) { ++pair_launches; return launch(b,r,"vj_ds41_tile_"+name+"_r2",(most+2*lanes-1)/(2*lanes)*(K/8),n,1,lanes,a,wait); }
        const bool far=ahead>1 && K>=8 && name!="dn_q5k_k16";''')
open(f,'w').write(t)
f='stg/tests/test_iq_tile_bounds.cpp';t=open(f).read()
t=one(t,'if (n.find("_s64")!=std::string::npos)','if (n.find("_s64")!=std::string::npos || n.find("_s32")!=std::string::npos)')
t=one(t,'if ((a.blocks+3)/4!=gy)','if ((n.find("_s32")!=std::string::npos?(a.blocks+1)/2:(a.blocks+3)/4)!=gy)')
t=t.replace('t.card.share=','t.card.bf_share=t.card.share=');open(f,'w').write(t)
f='stg/tools/iq_tile_prefill.cpp';t=open(f).read()
t=one(t,'if (v>0x7fff ||','if (v>0xffff ||')
t=re.sub(r'step\.card\.share=\(?(q|set)&0x4000\)?(!=0)?;',lambda m:m[0]+f' step.card.bf_share=({m[1]}&0x8000)!=0;',t);assert t.count('bf_share')==2,t.count('bf_share')
t=one(t,'two rows per lane.\n','two rows per lane. 8000 BF16 (router) reads weights once for 32 tokens. 200 also: two rows of Down per lane.\n')
i=t.index('                        if (last_ab && (step.card.share_launches!=0)');t=t[:i]+'                        if (last_ab && (step.card.bf_launches!=0)!=((set&0x8000)!=0)) { err="BF16 once for 32 tokens had no effect"; ok=false; break; }\n'+t[i:]
t=t.replace('step.card.share_launches=0','step.card.bf_launches=step.card.share_launches=0');assert 'bf_launches=step' in t
open(f,'w').write(t)
