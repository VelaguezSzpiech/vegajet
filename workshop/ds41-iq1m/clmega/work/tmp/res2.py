import re
def sub(p,fs):
    s=open(p).read(); i=[0]
    def f(m):
        r=fs[i[0]](m.group(1),m.group(2)); i[0]+=1; return r
    s=re.sub(r'<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n',f,s,flags=re.S); assert i[0]==len(fs),(p,i[0]); open(p,'w').write(s)
sub('core/ds41_iq1m_flow_m6.hpp',[
 lambda a,b:a.replace('sel_abort_va = 0ull) {','sel_abort_va = 0ull,')+b,
 lambda a,b:a+'''        // Raw selection (M=1): the union launch is skipped and the CSA kernel reads the selection itself; the peers' wait
        // for the selection above stays.
        const bool m1_raw_sel = (m == 1u && use_csa_m1 && need_union && use_csa_m1_rawsel);
        if (need_union && !m1_raw_sel) {
'''])
sub('core/ds41_iq1m_kfd_backend.cpp',[lambda a,b:a])
sub('core/ds41_iq1m_prefill_engine.hpp',[lambda a,b:a+b])
sub('tools/iq_prefill_decode.cpp',[lambda a,b:a])
