# sigs.py A.hsaco B.hsaco  kernels whose instructions differ
import subprocess,sys,re
def sig(f):
    t=subprocess.run(['/opt/rocm-6.4.1/lib/llvm/bin/llvm-objdump','-d',f],capture_output=True,text=True,check=True).stdout; cur=None;d={}
    for l in t.splitlines():
        m=re.match(r'^[0-9a-f]+ <(.*)>:',l)
        if m: cur=m[1];d[cur]=[]
        elif cur and l.startswith('\t'): d[cur].append(re.sub(r'\s*//.*','',l))
    return d
a,b=map(sig,sys.argv[1:3]); print('same:',sum(a[k]==b.get(k) for k in a),'of',len(a),'| differ:',[k for k in a if a[k]!=b.get(k)],'| new:',[k for k in b if k not in a])
