import re,pathlib

def stats(directory,log):
    info={}
    for line in pathlib.Path(log).read_text().splitlines():
        if line.startswith('vj_'):
            name,v,s,l,scr,text,*_=line.split(); info[name]=list(map(int,[v,s,l,text]))
    for file in sorted(pathlib.Path(directory).glob('*.isa')):
        for line in file.read_text().splitlines():
            m=re.match(r'([0-9a-f]+) <(\w+)>:',line)
            if m:
                base=int(m[1],16);name=m[2];row=info[name];row.extend([0]*10)
                continue
            m=re.search(r'// ([0-9A-Fa-f]+):',line)
            if not m or int(m[1],16)-base>=row[3]: continue
            for i,key in enumerate(['','s_barrier','ds_swizzle','ds_bpermute','_dpp','vmcnt(','lgkmcnt(','load_dwordx4','v_dot4','v_dot8']):
                row[i+4]+=int(key in line and not (i==7 and line.strip().startswith('s_')))
    return info
b=stats('before','baseline.gate'); a=stats('isa','gate.log')
print('symbol VGPR SGPR LDS text instructions barrier swizzle bpermute DPP vmwait lgkmwait loadX4 dot4 dot8')
for n in b: print(n,*[f'{x}/{y}' for x,y in zip(b[n],a[n])])
