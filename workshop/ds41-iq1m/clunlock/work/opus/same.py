# same.log from full.log and neg.log (fixed simulator only): complete Down output, registered object against the current one, add 0 and 1
import re,hashlib
L=open('full.log').read().splitlines(); assert L[-1]=='DONE' and not any('FAIL' in l or 'rror' in l for l in L)
ver=open('simtool/VERSION').read().strip(); assert ver in L and ver=='81b9c7ea7d1414cb'
h=lambda k:[l.split()[0] for l in L if l.endswith(k)][0]; new,old=h('/rows.hsaco'),h('/x0.hsaco')
sha=lambda f:hashlib.sha256(open(f,'rb').read()).hexdigest()
assert new==sha('cardmod/vj_ds41_iq1m_down_rows_f32_iq1s.hsaco') and old==sha('cardmod/vj_ds41_iq1m_down_m6_f32_iq1s.hsaco')
N=open('neg.log').read().splitlines(); bad=[l for l in N if l.startswith('FAIL')]   # bitEq is one flag per process, FAIL names the arm
assert sum(l=='FAILED' for l in N)==2 and sum(l.startswith('FAIL sx1@down_x1 ') for l in bad)>=2 and all('sx1@' in l for l in bad if l!='FAILED'),N
out=[]
for n in (4,7,20,30):
    m=[l for l in L if re.search(rf'MEASURED L{n}\.bin add=[01] rows@',l) and not l.startswith('mix')]
    assert len(m)==2 and all('bitEq=1' in l for l in m),(n,m)
    out.append(f'PASS real=1 bitEq=1 layer={n} rows=6 add=0,1 new={new[:12]} old={old[:12]} simulator={ver} (compiled objects run on the CPU)')
mix=[l for l in L if re.match(r'mix \d ALL PASS',l)]; assert len(mix)==9,mix
out.append(f'{len(mix)} random routings with re-cut real blocks equal; the same probe rejected the wrong kernel in both orders'); open('same.log','w').write('\n'.join(out)+'\n'); print('\n'.join(out))
