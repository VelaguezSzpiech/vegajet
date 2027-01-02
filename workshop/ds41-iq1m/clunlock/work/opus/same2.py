# same2.log from fin.log: complete Down output of the final objects (sim/fin) against the current ones, current simulator
import re,hashlib,glob
L=open('fin.log').read().splitlines(); assert L[-1]=='DONE' and not any('FAIL' in l or 'rror' in l or 'bitEq=0' in l for l in L); ver=L[0].split()[1]
sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()[:12]; out=[]
for f,ls in (('iq1s',(4,7,20,30)),('iq1m',(11,26)),('iq2xs',(10,38))):
    n,o=(sha(f'sim/fin/vj_ds41_iq1m_down_{k}_f32_{f}.hsaco') for k in ('rows','m6')); assert any(l.startswith(n) for l in L)
    for q in ls:
        m=[l for l in L if re.match(rf'{f} L{q} REAL 0: MEASURED .*down_rows',l)]; assert len(m)==2 and all('bitEq=1' in l for l in m),(q,m)
        out.append(f'PASS real=1 bitEq=1 layer={q} format={f} rows=6 add=0,1 new={n} old={o} simulator={ver} (compiled objects run on the CPU)')
s=[l for l in L if re.search(r'(MIX|SPARSE) \d+: ALL PASS',l)]; assert len(s)==21,len(s); out.append(f'{len(s)} mixed or sparse routings with re-cut real blocks equal'); open('same2.log','w').write('\n'.join(out)+'\n'); print('\n'.join(out))
