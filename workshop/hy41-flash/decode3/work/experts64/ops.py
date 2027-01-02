# ops.py   vector instructions of the inner loops, from the built module: per block of 256 weights and wave
import subprocess,re,collections,json
M='/srv/dev-bulk/builds/hy41/prefill/engine_v16/mod/vj_hy41_prefill_expert.hsaco'; B='/opt/rocm/llvm/bin/'
t=subprocess.run([B+'llvm-objdump','-d','--no-show-raw-insn',M],capture_output=True,text=True).stdout
out={}
for m in re.finditer(r'^([0-9a-f]+) <(vj_hy41_pre_(up|down)_(\w+?)_v7_t(\d))>:\n(.*?)(?=^[0-9a-f]+ <|\Z)',t,re.S|re.M):
    base=int(m[1],16); ins=[]
    for s in m[6].split('\n'):
        a=re.search(r'//\s*([0-9A-Fa-f]+):',s)
        if a: ins.append((int(a[1],16),s.split('//')[0].strip(),s))
    best=None                                                       # innermost loops: backward branches
    loops=[]
    for i,(ad,x,s) in enumerate(ins):
        b=re.match(r's_c?branch\w*\s+(\d+)',x)
        if b and int(b[1])>32767:
            to=ad+4-4*(65536-int(b[1])); loops.append((to,ad))
    T=int(m[5]); n=collections.Counter(); inner=[L for L in loops if not any(o!=L and o[0]>=L[0] and o[1]<=L[1] for o in loops)]
    L=max(inner,key=lambda L:sum(1 for a,x,_ in ins if L[0]<=a<=L[1] and x.startswith(('v_mac','v_fmac','v_fma','v_mad'))),default=None)
    for a,x,_ in ins:
        if L and L[0]<=a<=L[1]:
            k=x.split()[0] if x else ''
            n['mac' if re.match(r'v_(f?mac|fma|mad)_f',k) else 'valu' if k.startswith('v_') else 'lds' if k.startswith('ds_') else 'vmem' if k.startswith(('global','flat','buffer')) else 'smem' if k.startswith('s_load') else 'salu']+=1
    size=ins[-1][0]-ins[0][0]; out[f'{m[3]}_{m[4]}_{T}']=dict(n,size=size,loop=(L[1]-L[0]) if L else 0)
    print(m[3],m[4],'T',T,dict(n),'bytes',size,'loop',L[1]-L[0] if L else None,'valu+lds beside 256*T macs: %.0f'%(n['mac']+n['valu']+n['lds']-256*T))
json.dump(out,open('ops.json','w'))
