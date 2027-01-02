import re
def sub(p,fs):
    s=open(p).read(); i=[0]
    def f(m):
        r=fs[i[0]](m.group(1),m.group(2)); i[0]+=1; return r
    s=re.sub(r'<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n',f,s,flags=re.S); assert i[0]==len(fs),(p,i[0]); open(p,'w').write(s)
both=lambda a,b:a+b
sub('core/ds41_iq1m_kfd_backend.cpp',[both,both])
def st(a,b):
    a=a.replace('        const bool is_r1_type','        if (!gu_lut) {\n        const bool is_r1_type',1)
    return a+'        }\n        if (dn_lut) return enqueue_lut(buf, m, clamp_exp, add_to_out, false, launch);\n'
sub('core/ds41_iq1m_m6_step.hpp',[st])
def win(a,b):
    return a.replace('kFlowDescSlotStride = 8192u','kFlowDescSlotStride = 16384u').replace('573,440 B','622,592 B')
sub('core/ds41_iq1m_prefill_m6.hpp',[win,lambda a,b:a,lambda a,b:a])
