import re
def ed(f,rs):
    s=open(f).read()
    for a,b in rs:
        c=s.count(a); assert c==1,(f,c,a[:90]); s=s.replace(a,b)
    open(f,'w').write(s)
f='core/offload/ram_engine.hpp'; s=open(f).read()
def cut(a,b,new=''):
    global s
    i=s.index(a); j=s.index(b,i); s=s[:i]+new+s[j:]
s=re.sub(r'        Sizes r64_offset\{\}.*\n','',s); s=re.sub(r'            for \(auto& d:dense\) if \(d\.r64_bytes\[r\]\).*\n','',s)
cut('            size_t r64_total=0;','            slab[r]=align_up(slab[r],4096);')
cut('    static std::vector<uint8_t> r64_copy(','    bool load_dense(')
for a,b in [('                std::vector<uint8_t> copy=r64_copy(d,r,cut);\n',''),
 ('''                if (!dev.sdma_upload(r,base[r]+d.offset[r],cut.data(),cut.size()) ||
                    (!copy.empty() && !dev.sdma_upload(r,base[r]+d.r64_offset[r],copy.data(),copy.size()))) return false;
''','''                if (!dev.sdma_upload(r,base[r]+d.offset[r],cut.data(),cut.size())) return false;
''')]:
    assert s.count(a)==1,a; s=s.replace(a,b)
s,n=re.subn(r'                if \(auto copy=r64_copy.*\n','',s); assert n==1
open(f,'w').write(s)
f='core/offload/ram_target.hpp'; s=open(f).read(); i=s.index('            if (d.r64_bytes[r]) {'); j=s.index('            if (dense_r64::in_place()',i); s=s[:i]+s[j:]; open(f,'w').write(s)
f='core/ds41_iq1m_dense_r64.hpp'; s=open(f).read()
i=s.index('//   VJ_IQ_DENSE_R64=1'); j=s.index('#pragma once'); s=s[:i]+'''//   VJ_IQ_DENSE_P8=1  the matrices are stored that way at loading: same size, no copy; prompt and decode always read p8
'''+s[j:]
i=s.index('inline int mode()'); j=s.index('inline bool in_place()'); k=s.index('\n',j)+1
s=s[:i]+'''inline bool in_place() {
    static const bool v = [] { const char* e = std::getenv("VJ_IQ_DENSE_P8"); return e && *e == '1' && !e[1]; }();
    return v;
}
'''+s[k:]
s=s.replace('of a tensor that gets a copy on this card','of a tensor that is stored as p8 on this card'); open(f,'w').write(s)
import glob
for f in glob.glob('core/ds41_iq1m*')+['tools/iq_prefill_decode.cpp']+glob.glob('tests/test_iq_*.cpp'):
    s=t=open(f).read()
    s=s.replace('dense_r64::enabled()','dense_r64::in_place()').replace('VJ_IQ_DENSE_R64=2','VJ_IQ_DENSE_P8=1').replace('VJ_IQ_DENSE_R64','VJ_IQ_DENSE_P8')
    if s!=t: open(f,'w').write(s)
f='core/ds41_iq1m_flow_m6.hpp'; s=open(f).read()
s=s.replace('return flowsw::on(flowsw::kDenseR64) || dense_r64::images()','return dense_r64::images()')
s,n=re.subn(r'    // One to six rows on the p8 image \(switch.*\n.*\n','    // One to six rows on a matrix that is stored as p8.\n',s); assert n==1
s=s.replace(', switch=r64\\n','\\n'); open(f,'w').write(s)
f='core/ds41_iq1m_module_check.hpp'; s=open(f).read(); s=re.sub(r' ?\{flowsw::kDenseR64, "[a-z0-9_]+"\},','',s); open(f,'w').write(s)
f='core/ds41_iq1m_switches.hpp'; s=open(f).read(); s=re.sub(r'    kDenseR64 .*\n','    // bit 40 was r64 (second copy, dropped by the user on 2026-12-25): do not reuse\n',s); s=re.sub(r'    \{"r64", kDenseR64, nullptr\},\n','',s); open(f,'w').write(s)
f='tools/iq_prefill_decode.cpp'; s=open(f).read(); s=re.sub(r'.*flowsw::kDenseR64.*\n','',s); open(f,'w').write(s)
