# mtpbound.py LOG: MTP speed bound from measured numbers. For each prompt with a fixed k=3 run:
# tokens/step at depth k = 1 + a1 + a1a2 + ...; bound = zero-cost drafts, measured verify step T(M).
import json,sys
R={}
for l in open(sys.argv[1]):
    if l.startswith('VJ_M5N_RESULT'):
        d=json.loads(l.split(' ',1)[1]); R[d['id']]=d
def n(i): return len(R[i]['ids'])-1
T={}
for m in (1,2,3,4):
    for name in (f'C{m}',f'C{m}cell',f'C{m}m1cell'):
        if name in R: T[m]=R[name]['prefill_ms']/-(-R[name]['prompt_tokens']//m); break
print('verify step ms',{m:round(t,2) for m,t in T.items()})
tot={}
for i in R:
    if not i.endswith('/k3'): continue
    d=R[i]; b=i[:-3]; raw=R[b+'/raw']; rs=raw['decode_ms']/n(b+'/raw')
    a=[h/t if t else 0 for h,t in zip(d['hit'],d['tried'])][:3]
    e=[1]; p=1
    for x in a: p*=x; e.append(e[-1]+p)
    raws=1000/rs; bnd=[1000*e[k]/T[k+1] for k in range(4)]
    got={k:(1000*n(f'{b}/k{k}')/R[f'{b}/k{k}']['decode_ms'] if f'{b}/k{k}' in R else 0) for k in (1,2,3,0)}
    print(f"{b:16s} raw {raws:5.1f} acc {' '.join(f'{x:.2f}' for x in a)} tok/step {e[3]:.2f} | free-draft bound k1..3 {' '.join(f'{x:5.0f}' for x in bnd[1:])} = x{max(bnd)/raws:.2f} | got "+' '.join(f'k{k}:{v:.0f}' for k,v in got.items() if v)+f" | verify ms needed for 2x at k3 {e[3]*rs/2:.2f}")
