# instructions in each backward-branch loop of an object, by class
import re,subprocess,sys,collections
for f in sys.argv[1:]:
    t=subprocess.run(['/opt/rocm-6.4.1/llvm/bin/llvm-objdump','-d',f],capture_output=True,text=True).stdout
    ins=[(int(m[2],16),m[1].strip()) for m in re.finditer(r'^\s+(\S.*?)\s*// ([0-9A-F]{12}):',t,re.M)]
    at={a:i for i,(a,_) in enumerate(ins)}
    for i,(a,s) in enumerate(ins):
        m=re.match(r's_c?branch\S*\s+(\d+)',s)
        if m and int(m[1])>32767:
            j=at.get(a+4+4*(int(m[1])-65536))
            if j is None: continue
            c=collections.Counter()
            for _,x in ins[j:i+1]:
                o=x.split()[0]
                c['mem' if re.match('global|flat|buffer|tbuffer',o) else 'fma' if re.search('fma|mac|mad_f|mad_mix',o) else 'ds' if o.startswith('ds_') else 'valu' if o[0]=='v' else 'wait' if 'wait' in o else 'salu']+=1
            print(f.split('/')[-2:],'loop',i-j+1,dict(c))
