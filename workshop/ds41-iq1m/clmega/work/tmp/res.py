import re,sys
p='core/ds41_iq1m_prefill_m6.hpp'; s=open(p).read()
def f(m):
    a,b=m.group(1),m.group(2)
    return b.replace('auto* k = b.kernel(r, name);','auto* k = call_resolve_kernel(b, r, name, 0);')
s,n=re.subn(r'<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n',f,s,flags=re.S); print(n)
open(p,'w').write(s)
