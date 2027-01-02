import sys,os,io,contextlib,collections,math
trace='clmega/work/traces/mega12-trace-p1200.tsv'
src=open('clmri/src/tools/vj_step_crit.py').read()
for rows in (1,6):
    sys.argv=['x',trace,str(rows),'--top','0']
    ns={}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src,'vj_step_crit.py','exec'),ns)
    res=ns['res']; N=len(res)
    # load fetch loss per launch from cold_sim table
    per={}
    for l in open(f'dsmoe/work/cold_sim_m{rows}.txt'):
        p=l.split()
        if len(p)>=6 and (p[0].startswith('vj_') or p[0]=='kfd_memcpy_u32'):
            try: per[p[0]]=float(p[4])/float(p[1])
            except: pass
    # normalize step_crit short names
    def full(n):
        if n.startswith('kfd_memcpy'): return 'kfd_memcpy_u32'
        if n.startswith('vj_ds41_iq1m_'): n=n[len('vj_ds41_iq1m_'):]
        if n.endswith('_f32'): n=n[:-4]
        return 'vj_ds41_iq1m_'+n
    cnt=collections.Counter(); totloss=0.0; totus=0.0
    for (T,acc,perl,seg),M,marks,Q in res:
        for a,b,r,l,w in seg:
            if w.startswith('kernel '):
                # format 'kernel r0 NAME' or 'kernel rP NAME'
                parts=w.split(' ',2); tag=parts[2]; name=full(tag.replace(' [routed]',''))
                # only low-group kernels in our sim table
                if name in per:
                    cnt[(r, name, tag)]+=1/N
    print('=== rows',rows,'steps',N)
    for (r,name,tag),c in sorted(cnt.items(), key=lambda kv:-kv[1]*per[kv[0][1]]):
        # r in seg is rank? in walk add args k.r; yes
        loss=c*per[name]
        totloss+=loss
        print(f'path count/step {c:6.2f} rank {r} {name:36s} per-launch {per[name]:6.2f} loss/step {loss:7.2f}')
    print('SUM low-group fetch245 loss on critical path per step us:',round(totloss,2))
