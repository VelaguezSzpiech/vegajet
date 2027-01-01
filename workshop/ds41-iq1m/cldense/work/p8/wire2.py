import re
def ed(f,rs):
    s=open(f).read()
    for a,b,*n in rs:
        c=s.count(a); assert c==(n[0] if n else 1),(f,c,a[:90]); s=s.replace(a,b)
    open(f,'w').write(s)
ed('core/ds41_iq1m_tile.hpp',[
('#include "core/ds41_iq1m_prefill_engine.hpp"\n','#include "core/ds41_iq1m_prefill_engine.hpp"\n#include "core/ds41_iq1m_dense_r64.hpp"\n'),
('+(eight?"_k8":""),','+(eight?"_k8":p8(r,w)),'),
('return launch(b,r,std::string("vj_ds41_tile_")+name,(nr+lanes-1)/lanes,t/16,1,lanes,a,wait);','return launch(b,r,std::string("vj_ds41_tile_")+name+p8(r,w),(nr+lanes-1)/lanes,t/16,1,lanes,a,wait);'),
('    template<class B,class A> bool launch(B& b,unsigned r,const std::string& name,','    // A matrix stored as p8 (VJ_IQ_DENSE_R64=2) has its own kernels; a missing one stops the prompt.\n    static const char* p8(unsigned r,uint64_t w) { return dense_r64::images().only(r,w)?"_p8":""; }\n    template<class B,class A> bool launch(B& b,unsigned r,const std::string& name,'),
('            for (auto* n:mods) if (!b.dev_.load_hsaco(r,dir+"/vj_ds41_tile_"+n+".hsaco",err)) return false;\n','            for (auto* n:mods) if (!b.dev_.load_hsaco(r,dir+"/vj_ds41_tile_"+n+".hsaco",err)) return false;\n            if (dense_r64::in_place()) for (auto* n:{"q5k_1280","q5k_2048","q5k_3072","q5k_4096","q5k_2048_cut","q5k_3072_cut"}) if (!b.dev_.load_hsaco(r,dir+"/vj_ds41_tile_"+n+"_p8.hsaco",err)) return false;\n')])
s=open('cmake/hsaco_manifest.cmake').read()
out=[]
for l in s.split('\n'):
    out.append(l)
    if 'NAME vj_ds41_tile_q5k_' in l and '5120' not in l:
        n=re.search(r'NAME (vj_ds41_tile_q5k_\w+)',l)[1]; out.append(l.replace(n,n+'_p8').replace('TYPE=1005','TYPE=1008'))
    if 'NAME vj_ds41_iq1m_dense_r64 ' in l: out[-1]='vj_hsaco_register(NAME vj_ds41_iq1m_dense_p8 SRC ops/kernels/vj_ds41_iq1m_dense_p8.hip LANE ds41_step0 FLAGS -mllvm -pragma-unroll-threshold=1000000)'
open('cmake/hsaco_manifest.cmake','w').write('\n'.join(out))
B='core/ds41_iq1m_kfd_backend.cpp'
ed(B,[('/vj_ds41_iq1m_dense_r64.hsaco"','/vj_ds41_iq1m_dense_p8.hsaco"'),
('        kc.q5k_r64 = kernel(r, "vj_ds41_iq1m_dense_q5k_r64_row1_f32");\n        if (dense_r64::enabled() && !kc.q5k_r64) return set_err(err, "enable_flow_m6: VJ_IQ_DENSE_R64 needs vj_ds41_iq1m_dense_r64.hsaco");\n',
'''        for (unsigned m = 0; m < 6; ++m) {
            kc.q5k_p8[m] = kernel(r, m ? "vj_ds41_iq1m_dense_q5k_p8_m" + std::to_string(m + 1) + "_f32" : "vj_ds41_iq1m_dense_q5k_p8_row1_f32");
            if (dense_r64::enabled() && !kc.q5k_p8[m]) return set_err(err, "enable_flow_m6: VJ_IQ_DENSE_R64 needs vj_ds41_iq1m_dense_p8.hsaco");
        }
'''),
('    if (std::strcmp(name, "vj_ds41_iq1m_dense_q5k_r64_row1_f32") == 0) return kc.q5k_r64;\n','''    if (std::strcmp(name, "vj_ds41_iq1m_dense_q5k_p8_row1_f32") == 0) return kc.q5k_p8[0];
    if (std::strncmp(name, "vj_ds41_iq1m_dense_q5k_p8_m", 27) == 0 && name[27] >= '2' && name[27] <= '6') return kc.q5k_p8[name[27] - '1'];
''')])
ed('core/ds41_iq1m_kfd_backend.hpp',[('const kfd::LoadedKernel* q5k_r64 = nullptr;','const kfd::LoadedKernel* q5k_p8[6] = {}; // one row, two to six rows')])
ed('core/ds41_iq1m_module_check.hpp',[('{flowsw::kDenseR64, "vj_ds41_iq1m_dense_q5k_r64_row1_f32"}','{flowsw::kDenseR64, "vj_ds41_iq1m_dense_q5k_p8_row1_f32"}, {flowsw::kDenseR64, "vj_ds41_iq1m_dense_q5k_p8_m6_f32"}'),('"vj_ds41_iq1m_dense_r64.hsaco"','"vj_ds41_iq1m_dense_p8.hsaco"')])
ed('core/ds41_iq1m_switches.hpp',[('// one row: q_b, output_a and output_b on the 64-row interleaved copy (needs VJ_IQ_DENSE_R64=1 at load); goes before row1pairs','// q_b, output_a and output_b on the p8 image, one to six rows (needs VJ_IQ_DENSE_R64=1 at load; with =2 always on); goes before row1pairs')])

G='ops/kernels/vj_ds41_iq1m_tile_gemm.hip'
ed(G,[('#if VJ_TG_TYPE==1008\n    const uint64_t w=a.w+uint64_t((z*a.rows+safe)>>6)*uint64_t((a.cols>>8)*kBlock); // rows per group: a multiple of 64\n#else\n    const uint64_t w=a.w+(uint64_t(z)*a.rows+safe)*uint64_t((a.cols>>8)*kBlock);\n#endif\n',
'    const uint64_t w=a.w+row_at(uint64_t(z)*a.rows+safe,a.cols);\n'),
('    product(a.w+uint64_t(safe)*uint64_t((a.cols>>8)*kBlock),','    product(a.w+row_at(safe,a.cols),'),
('constexpr unsigned K=VJ_TG_K,Q=8;','// Byte distance of a row of a dense matrix. p8: 64 rows share a tile, rows per group are a multiple of 64.\nFI uint64_t row_at(uint64_t row,unsigned cols) {\n#if VJ_TG_TYPE==1008\n    row>>=6;\n#endif\n    return row*uint64_t((cols>>8)*kBlock);\n}\nconstexpr unsigned K=VJ_TG_K,Q=8;')])
ed(B,[('    if (!initialized_ || rank >= kTpWorld || !w_handle || dev_.drain_requested()) return false;\n    const RankScratch& sc','    if (!initialized_ || rank >= kTpWorld || !w_handle || dev_.drain_requested()) return false;\n    if (dense_r64::images().only(rank, w_handle)) return false; // stored as p8: these kernels read the packed layout\n    const RankScratch& sc')])
s=open(B).read()
k='        const uint32_t ng = op.n_groups ? op.n_groups : 1u;\n        if (op.rank >= kTpWorld || rank_used'
assert s.count(k)==1; s=s.replace(k,'        if (op.rank < kTpWorld && dense_r64::images().only(op.rank, op.w_handle)) return false; // stored as p8\n'+k); open(B,'w').write(s)
ed('core/ds41_iq1m_runtime.cpp',[('        if (!backend_.attention(frame)) return set_err(','        if (dense_r64::in_place()) return set_err(err,"attention without the flow chain cannot read p8 matrices (VJ_IQ_DENSE_R64=2)");\n        if (!backend_.attention(frame)) return set_err(')])
ed('core/ds41_iq1m_prefill_engine.hpp',[('            if (use_m6) {\n                if (!m6_tx.attention(','            if (dense_r64::in_place()) return fail("prefill attention without tiles cannot read p8 matrices (VJ_IQ_DENSE_R64=2)");\n            if (use_m6) {\n                if (!m6_tx.attention(')])
s=open('core/kernarg_pointers.inc').read(); o='{"vj_ds41_iq1m_dense_q5k_r64_row1_f32", 56u, 0x1full},\n'; assert o in s
s=s.replace(o,''.join('{"vj_ds41_iq1m_dense_q5k_p8_m%d_f32", 64u, 0x1full},\n'%m for m in range(2,7))+o.replace('r64','p8'))
def tile(l): return l
s=re.sub(r'\{"(vj_ds41_tile_q5k_(?:1280|2048|3072|4096)(?:_cut)?)"(.*\n)',lambda m:m[0]+'{"'+m[1]+'_p8"'+m[2],s); open('core/kernarg_pointers.inc','w').write(s)
s=open('ops/kernels/hsaco_gates.txt').read()
s=s.replace('vj_ds41_iq1m_dense_q5k_r64_row1_f32 tiled\n','vj_ds41_iq1m_dense_q5k_p8_row1_f32 tiled\n'+''.join('vj_ds41_iq1m_dense_q5k_p8_m%d_f32 tiled\n'%m for m in range(2,7)))
s=re.sub(r'(?m)^(vj_ds41_tile_q5k_(?:1280|2048|3072|4096)(?:_cut)?) (.*\n)',lambda m:m[0]+m[1]+'_p8 '+m[2],s); open('ops/kernels/hsaco_gates.txt','w').write(s)
