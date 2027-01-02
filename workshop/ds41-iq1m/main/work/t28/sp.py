import re,collections,sys
for f in sys.argv[1:]:
    c=collections.defaultdict(list); w=collections.defaultdict(list); s=[]
    for l in open(f):
        if m:=re.match(r'MEASURED prefix phase=(\S+) pos=(\d+) \S+ csa_us=([\d.]+) hc_pre_us=([\d.]+) key_us=([\d.]+) select_us=([\d.]+)',l):
            if m[1]!='text' and m[1]!='time':
                c[int(m[2])//400*400].append((float(m[3])/1e3,float(m[4])/1e3,float(m[6])/1e3))
        if m:=re.match(r'MEASURED T1 phase=(\S+) pos=(\d+) forward_us=([\d.]+).*wait_ns=(\d+)',l): w[m[1]].append((int(m[2]),float(m[3])/1e3,float(m[4])/1e6))
    av=lambda v,i:sum(x[i] for x in v)/len(v)
    print(f,'attention/hc/select ms by pos',{k:tuple(round(av(v,i),1) for i in range(3)) for k,v in sorted(c.items())})
    for k in ('fit-code','fit-prose','test-code','test-prose'):
        v=w[k]; h=[x for x in v if x[0]<200]; q=[x for x in v if x[0]>=1000]
        print('  %-10s first 200: %.1f  from 1000: %.1f ms (%.1f tok/s), wait %.1f'%(k,av(h,1),av(q,1),1e3/av(q,1),av(q,2)))
