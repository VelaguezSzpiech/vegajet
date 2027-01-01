import re,sys
def res(p,f):
    s=open(p).read(); n=[0]
    def g(m):
        n[0]+=1; return f(n[0],m.group(1),m.group(2))
    s=re.sub(r'<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> 9ddc48ad\n',g,s,flags=re.S); assert '<<<<<<<' not in s,p
    open(p,'w').write(s); print(p,n[0])
def step(n,a,b):
    if n==1: return ("            const bool m25 = m25_fast();\n"+a.replace("buf.live_grid && m == 6 && gz_sym","buf.live_grid && (m == 6u || (m25 && m >= 2u)) && gz_sym"))
    if n==2: return b.replace("kDownRowsSymbol","down_rows_symbol(phase.down_type)").replace("down_rows_iq1s checks","the kernels check")
    if n==3: return a+b.split('\n')[0]+'\n'
    if n==4:
        b=b.replace("bool m_ok = (m == 6u) || (m25_fast()","bool m_ok = (m == 6u) || (m25_fast() && phase.down_type == uint32_t(GgmlType::IQ1_S)")
        return b.replace("phase.down_type != uint32_t(GgmlType::IQ1_S) ||","!down_rows_symbol(phase.down_type) ||")
res('core/ds41_iq1m_m6_step.hpp',step)
res('core/ds41_iq1m_module_check.hpp',lambda n,a,b:''.join(l+'\n' for l in a.split('\n') if l and 'kRow1Pairs' not in l)+b)
res('core/ds41_iq1m_switches.hpp',lambda n,a,b:b if n==1 else a+b)
def t(n,a,b):
    print(a[-900:]);return a
res('tests/test_iq_prefill_flow_m6.cpp',t)
res('tools/iq_prefill_decode.cpp',lambda n,a,b:a+b)
