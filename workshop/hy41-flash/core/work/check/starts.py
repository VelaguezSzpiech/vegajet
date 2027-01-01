# All gpuq jobs of 25 Dec (every project) from the system journal, their true predecessor on the same card, layout from the card logs.
import subprocess,re,datetime as D,collections
H='/srv/dev/projects/hy41-flash/'; S='/srv/dev/projects/ds41-iq1m/'
t=''
for b in ('-2','-1','0'): t+=subprocess.run(['journalctl','-b',b,'-t','systemd','--since','2026-12-25 00:00','-o','short-iso','--no-pager','-g','gpuq-job'],capture_output=True,text=True).stdout
J={}
for l in t.splitlines():
    m=re.search(r'^(\S+) .*?gpuq-job-(\d+)-([0-9a-f]{32})',l)
    if not m: continue
    w=D.datetime.fromisoformat(m[1]).replace(tzinfo=None); j=J.setdefault(m[3],{'mask':int(m[2]),'id':m[3]})
    if 'Started' in l: j['s']=w
    elif 'Deactivated' in l or 'Failed' in l or 'failed' in l or 'exited' in l: j.setdefault('e',w)
logs=[]
for root in (H,S):
    try: L=open(root+'CARD-LOG.tsv')
    except OSError: continue
    for l in L:
        x=l.rstrip('\n').split('\t'); p=[y for y in x if y.endswith('.log')]
        try: logs.append((D.datetime.strptime('2026-'+x[0],'%Y-%m-%d %H:%M:%S'),x[1]+'/'+x[2],p[0] if p else ''))
        except (ValueError,IndexError): pass
def info(j):
    c=[g for g in logs if j.get('e') and abs((g[0]-j['e']).total_seconds())<=3]
    c.sort(key=lambda g:abs((g[0]-j['e']).total_seconds()))
    j['n']=c[0][1] if c else '?'; j['ring']=None; j['f']=False; j['pay']=None; j['gib']=None; j['up']=False
    if c and c[0][2]:
        try: t=open(c[0][2],errors='replace').read()
        except OSError: return
        r=re.search(r'GPU 0: VJ_VRAM_KERNARG=uc: kernarg ring in CPU-visible VRAM @ (0x[0-9a-f]+)',t); j['ring']=int(r[1],16) if r else None
        r=re.search(r'payload @ (0x[0-9a-f]+)',t); j['pay']=int(r[1],16) if r else None
        r=re.search(r'of ([0-9.]+) GiB used',t) or re.search(r'arena ([0-9.]+) GiB',t); j['gib']=float(r[1]) if r else None
        j['f']='rank=0 rptr=0 wptr=2' in t; j['up']='vegajet::kfd' in t
A=sorted((j for j in J.values() if 's' in j),key=lambda j:j['s']); [info(j) for j in A]
print(len(A),'jobs of all projects;',sum(j['n']!='?' for j in A),'with a log')
last={}
for j in A:
    q=[last[c] for c in range(3) if j['mask']>>c&1 and c in last]; j['p']=max(q,key=lambda q:q['s']) if q else None
    for c in range(3):
        if j['mask']>>c&1: last[c]=j
    j['gap']=(j['s']-j['p']['e']).total_seconds() if j['p'] and 'e' in j['p'] else None
def hx(v): return hex(v) if v else '-'
print('FAULTS: start, program, ring, arena GiB | true predecessor, pause, its ring, arena GiB')
for j in A:
    if j['f']: p=j['p']; print(j['s'].strftime('%H:%M:%S'),j['n'],'mask',j['mask'],hx(j['ring']),j['gib'],'|',p and (p['n'],p['s'].strftime('%H:%M:%S'),'mask',p['mask'],hx(p['ring']),hx(p['pay']),p['gib']),'pause',j['gap'])
U=[j for j in A if j['up']]
def tab(name,key):
    d=collections.defaultdict(lambda:[0,0])
    for j in U:
        k=key(j); d[k][0]+=1; d[k][1]+=j['f']
    print(name); [print('  ',k,'starts',v[0],'faults',v[1]) for k,v in sorted(d.items(),key=lambda z:str(z[0]))]
tab('pause since the true predecessor (s)',lambda j:'none' if j['gap'] is None else 'a <5' if j['gap']<5 else 'b 5-30' if j['gap']<30 else 'c 30-120' if j['gap']<120 else 'd >120')
tab('arena GiB',lambda j:j['gib'] and round(j['gib'],1))
tab('ring at the same address as the predecessor',lambda j:None if not(j['ring'] and j['p'] and j['p']['ring']) else j['ring']==j['p']['ring'])
tab('mask',lambda j:j['mask'])
print('predecessor project of 30.4 GiB starts:'); [print('  ',j['s'].strftime('%H:%M:%S'),j['n'],'FAULT' if j['f'] else 'ok',j['p'] and j['p']['n'],hx(j['p'] and j['p']['ring']),j['gap']) for j in U if (j['gib'] or 0)>30]
# Correction of 14:10 (coordinator): the grant is not the start of the program (card.sh waits 10 s inside the job since about noon). Count to the fault itself, from the kernel log.
K=''
for b in ('-2','-1','0'): K+=subprocess.run(['journalctl','-k','-b',b,'--since','2026-12-25 00:00','-o','short-iso-precise','--no-pager','-g','in page starting at address'],capture_output=True,text=True).stdout
W=[D.datetime.fromisoformat(l.split()[0]).replace(tzinfo=None) for l in K.splitlines() if 'in page starting' in l]
print('START-UP FAULTS, seconds: end of the true predecessor -> grant -> fault in the kernel log')
for j in A:
    if j['f']:
        w=[x for x in W if -1<=(x-j['s']).total_seconds() and x<=j.get('e',x)+D.timedelta(seconds=2)]
        print('  ',j['s'].strftime('%H:%M:%S'),j['n'],'grant',j['gap'],'fault',round((w[0]-j['p']['e']).total_seconds(),1) if w and 'e' in j['p'] else '?', 'after grant',round((w[0]-j['s']).total_seconds(),1) if w else '?')
