"""Forecast of the dense launches of the six-row step at 1..6 rows: same launches as in the traced step, only m_tokens changed. Memory empty."""
import sys,struct,collections,statistics,glob,json,numpy as np
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import card,isa
MD='/srv/dev/projects/ds41-iq1m/clmega/work/mod/m12'; TR='/srv/dev/projects/ds41-iq1m/clmega/work/traces/mega12-trace-p1200.tsv'
want={'vj_ds41_iq1m_dense_q5k_m6_f32':32,'vj_ds41_iq1m_dense_q8_0_m6_f32':32,'vj_ds41_iq1m_dense_q5k_gu_m6_f32':None,'vj_ds41_iq1m_mixpair_m6_q5':32}
mods={}
for n in want: mods[n]=isa.Code(f'{MD}/{n}.hsaco') if glob.glob(f'{MD}/{n}.hsaco') else None
if None in mods.values():
    for f in glob.glob(MD+'/*.hsaco'):
        c=isa.Code(f)
        for n in c.kd:
            if n in want: mods[n]=c
seen=collections.defaultdict(lambda:[[],b'']); steps=set(); rows={}
for l in open(TR):
    x=l.rstrip('\n').split('\t')
    if x[0]=='M' and len(x)>3: rows[x[1]]=x[2]
L=[l.rstrip('\n').split('\t') for l in open(TR) if l.startswith('P')]
for x in L:
    n=x[4].split('@')[0]
    if rows.get(x[1])!='6' or n not in want: continue
    ka=bytes.fromhex(x[17]); steps.add(x[1])
    s=struct.unpack_from('<IIIIIII',ka,24)
    k=(n,int(x[2]),int(x[5]),int(x[6]),int(x[7]),int(x[12]),int(x[13]),int(x[14]),int(x[15]),s); seen[k][0].append((int(x[11])-int(x[10]))/25); seen[k][1]=ka
res=collections.defaultdict(lambda:[0.]*8)
for k,(us,ka) in sorted(seen.items()):
    n,rank,gx,gy,wx,a12,wy,wz,seg,s=k; cnt=len(us)/len(steps); row=[]
    name=n; g=gx
    if 'mixpair' in n: name='vj_ds41_iq1m_dense_q5k_m6_f32'; g=gx-60*256; ka=ka[:56]
    if 'gu_m6' in n:
        R,CO=struct.unpack_from('<II',ka,32); mo=40; p=struct.unpack_from('<QQQQ',ka); w=R*(CO//256)*176+65536; size=(w,w,6*CO*4+65536,6*8192*4)
    else:
        R,CO,_,ng,xs,ys=struct.unpack_from('<6I',ka,24); mo=32; ng=max(1,ng); p=struct.unpack_from('<QQQ',ka); size=(ng*R*(CO//256)*(272 if 'q8' in n else 176)+65536,6*max(xs,ng*CO)*4+65536,6*max(ys,ng*R)*4+65536)
    segs=[(q&~4095,np.zeros(z+8192,np.uint8)) for q,z in zip(p,size)]
    for m in (1,2,3,4,5,6):
        b=bytearray(ka); struct.pack_into('<I',b,mo,m)
        try: r=card.launch(mods[name],name,bytes(b),(g,max(1,gy),max(1,a12)),(wx,max(1,wy),max(1,wz)),segs,par={},lds_extra=seg,threads=2,dry=True); row.append(r['us'])
        except Exception as e: row.append(0.); print(str(e)[-90:])
    print(f'{n[13:]:22} r{rank} rows={R} cols={CO} ng={ng if 'gu_m6' not in n else 1} n/step={cnt:.0f} card6={statistics.median(us):.1f} sim1..6=',[round(v,1) for v in row],flush=True)
    for i,v in enumerate(row): res[(n[13:],rank)][i]+=cnt*v
    res[(n[13:],rank)][6]+=cnt*statistics.median(us)
for k,v in res.items(): print(k,'us per step m=1..6',[round(x) for x in v[:6]],'card at 6:',round(v[6]))
