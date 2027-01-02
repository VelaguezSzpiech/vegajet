"""reproof.py: the four proofs with the logs of the corrected simulator (s7, s20, s11, s10, s4: middle route of six rows, compiled kernels of m20dt, real weights)."""
import json,re
S='../../src/proofs/'; L='clrace3/work/gu/'; K='vj_ds41_iq1m_'; V=json.load(open('s7.json'))['model']; J={n:json.load(open(n+'.json')) for n in ('s7','s20','s11','s10','s4')}
for n,j in J.items(): assert j['model']==V=='d6476e8ccf61' and j['rc']==0 and not j['stopped'] and not j['failed'],n
us=lambda n,k: J[n]['kernels'][K+k]['us']
def part(q,n,base,new,delta=None):
    b,w=sum(us(n,k) for k in base),sum(us(n,k) for k in new); q['simulated']={'base':{'log':L+n+'.json','kernels':{K+k:1 for k in base}},'new':{'log':L+n+'.json','kernels':{K+k:1 for k in new}}}; q['delta_us']=round(delta if delta is not None else b-w,1); return round(b,1),round(w,1)
# same values: one line per route from the ROUTE lines of the compiled probe
out={'gu':[],'down':[],'q1':[]}
for f in ('n7','n20','ng','n11','n10','n4'):
    t=open(f+'.log').read(); assert 'PASS real=1 bitEq=1' in t and 'rc=0' in t and json.load(open(f+'.json'))['model']==V,f; sec=''; base=0
    for l in t.splitlines():
        if l.startswith('== '): sec=l.split()[1]; lay=l.split()[-1]
        m=re.match(r'ROUTE (\S+) experts=(\d+) .*?(m6|rows|toks|old|new|vj_\w+) +us=([\d.]+) .*?different=(\d+)',l)
        if not m: continue
        assert m[5]=='0'
        if m[3] in ('m6','old'): base=m[4]; continue
        out[sec].append(f'PASS real=1 bitEq=1 layer={lay} route={m[1]} experts={m[2]} old={base} new={m[4]} us arm={m[3]} different=0 simulator={V} log={f}.log')
for k,v in out.items(): open(f'same_{k}_{V[:6]}.log','w').write('\n'.join(v)+'\n'); print(k,len(v))
cpu=[l for l in open('../cpu_kernels19.log') if 'rc=0' in l and 'PASS' in l]+[l for f in ('../lists19-12498.log','../lists19-1040000.log') for l in open(f) if l.startswith('PASS') or l.startswith('==')]
for k,v in out.items(): open(f'cpu_{k}_{V[:6]}.log','w').write('\n'.join(v)+'\n'+''.join(cpu))
R=re.compile
def save(s,p,why,saved):
    n=round(sum(q['layers']*q['delta_us'] for q in p['impact']['parts']),1); p['impact']['step_us_saved']=n; p['forecast_us']=round(p['baseline_us']-n/6,6)
    json.dump(p,open(S+s+'/proof.json','w'),indent=1); j=json.load(open(S+s+'/p.json')); j['after']['layer_overhead_us']=round(882-n/40,3); j['evidence']['layer_overhead_us']={'label':'DERIVED','source':why+f' / 40 layers; kernel simulator {V} for old and new, not measured.'}; json.dump(j,open(S+s+'/p.json','w'),indent=1); print(s,n)
def common(p,k): p['same_values']=L+f'same_{k}_{V[:6]}.log'; p['cpu_check']={'log':L+f'cpu_{k}_{V[:6]}.log'}
s='iq1-gu-deal'; p=json.load(open(S+s+'/proof.json')); b=part(p['impact']['parts'][0],'s7',['gu_m6_f32_iq1s@2112'],['gu_split@120','gu_deal_f32_iq1s@120'],float(__import__('sys').argv[1])); common(p,'gu')
p['inputs'][1].update(value=list(b),source=L+f's7.json, simulator {V}'); p['inputs'][2].update(value=json.loads(__import__('sys').argv[2]),source=L+'pass3.py: straight lines through three simulated routes per row count, applied to every real group of consecutive words; simulated, not measured'); save(s,p,f'13 IQ1_S gate/up layers x {p["impact"]["parts"][0]["delta_us"]} us (straight lines over real groups of six words, work/gu/pass3.py)',0)
s='iq1-gu-rows-q1'; p=json.load(open(S+s+'/proof.json')); q=p['impact']['parts'][0]; b=part(q,'s20',[k.replace(K,'') for k in J['s20']['kernels'] if 'gu_flat' in k],[k.replace(K,'') for k in J['s20']['kernels'] if 'gu_rows' in k]); common(p,'q1')
p['inputs'][1].update(value=b[1],source=L+f's20.json (layer 20), simulator {V}; gu_flat_q1_0 gives {b[0]} there'); save(s,p,f'19 Q1_0 gate/up layers x {q["delta_us"]} us',0)
s='iq1-down-rows-typed'; p=json.load(open(S+s+'/proof.json')); a=part(p['impact']['parts'][0],'s11',['down_m6_f32_iq1m@320'],['down_rows_f32_iq1m@60']); b=part(p['impact']['parts'][1],'s10',['down_m6_f32_iq2xs@320'],['down_rows_f32_iq2xs@60']); common(p,'down')
p['inputs'][1].update(value=[a[1],b[1]],source=L+f's11.json and s10.json, simulator {V}'); save(s,p,f'(4 IQ1_M x {p["impact"]["parts"][0]["delta_us"]} us + 4 IQ2_XS x {p["impact"]["parts"][1]["delta_us"]} us)',0)
s='iq1-down-toks'; p=json.load(open(S+s+'/proof.json')); q=p['impact']['parts'][0]; b=part(q,'s4',['down_rows_f32_iq1s@60'],['down_toks_f32_iq1s@60']); common(p,'down')
p['inputs'][0].update(value=json.loads(__import__('sys').argv[3]),source=L+'pass3.log'); p['inputs'][1]['source']+=f'; forecast repeated with simulator {V}, unchanged ({L}r1-4/11/10.log)'; save(s,p,f'26 IQ1_S Down layers x {q["delta_us"]} us against down_rows (middle route)',0)
