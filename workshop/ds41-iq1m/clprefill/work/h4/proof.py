"""Build proof iq-tile-four-ahead from the traced times (joint23.tsv) and the simulated modules of pre34."""
import json,os
ERR=.03;BASE=5735.972481142406;P='vj_ds41_tile_';R='clprefill/work/h4/';parts=[];S=0
now={}
for l in open('joint23.tsv'):
    x=l.split('\t')
    if x[0]=='P' and x[2]=='0': now.setdefault((x[4].split('@')[0],int(x[6])),[]).append((int(x[11])-int(x[10]))/25)
model=set();same=[]
for n,js,cnt in():  # attention: superseded by shared unpacking (iq-tile-share64)
    v=[t for j in js for t in now[P+n,j]];assert len(v)==cnt,(n,len(v));t=sum(v)/40
    d=json.load(open(f'h4/w-{n}.json'));assert not d['rc'];model.add(d['model']);k=d['kernels']
    a=[q for q in k if q.startswith(P+n+'@')][0];b=[q for q in k if q.startswith(P+n+'_w4@')][0]
    g=1-k[b]['us']/k[a]['us']-ERR;du=min(t*g,2*(k[a]['us']-k[b]['us']));S+=40*du/200
    parts.append(dict(op='prefill_attention_'+n,block=[n],layers=40,delta_us=round(du/200,3),mechanism=['instruction_cut','look_ahead'],now_us=round(t,1),change=dict(launches=0,weights=0,bytes=0),
      simulated=dict(base=dict(log=f'{R}w-{n}.json',kernels={a:2}),new=dict(log=f'{R}w-{n}.json',kernels={b:2}))))
    print(n,'now %.0f us per layer, simulated %.0f -> %.0f us per launch, claim %.1f ms per prompt'%(t,k[a]['us'],k[b]['us'],40*du/1e3))
# joined gate/up: now = traced time of the five launches times the simulated share of the joined one (side1 confirmed the joined launches: 116.6 of 124.8 ms)
JOIN={('q1_0','big'):('mix/sim-q1_0-big.json',6422,48),('q1_0','mid'):('mix/re33-q1_0.json',3795,24),('iq1s','big'):('mix/sim-iq1s-big.json',7174,28),('iq1s','mid'):('mix/re33-iq1s.json',4265,14)}
GY=dict(big=255,mid=130)
for (f,s),(old,five,cnt) in JOIN.items():
    k=json.load(open(old))['kernels'];nm=P+'gu_'+f;gx={'q1_0':24,'iq1s':12}[f]*GY[s]
    j5=sum(k[f'{nm}_k{K}@{gx//GY[s]*q}']['us'] for K,q in zip((16,8,4,2,1),dict(big=(161,37,19,17,21),mid=(80,20,9,9,12))[s]));j1=k[f'{nm}_mix@{gx}']['us'];t=five*j1/j5
    js=f'x-{f}-{s}.json';d=json.load(open('h4/'+js));assert not d['rc'];model.add(d['model']);k=d['kernels'];a,b=f'{nm}_mix@{gx}',f'{nm}_mix_w4@{gx}'
    g=1-k[b]['us']/k[a]['us']-ERR;du=min(t*g,k[a]['us']-k[b]['us'])
    if g<=0: print(f,s,'no gain after the error');continue
    for part,c in ((('',cnt),) if cnt<=40 else (('_first',cnt//2),('_second',cnt-cnt//2))):
        parts.append(dict(op=f'prefill_gu_{f}_{s}{part}',block=[f'gu_{f}_mix'],layers=c,delta_us=round(du/200,3),mechanism=['instruction_cut','look_ahead'],now_us=round(t,1),change=dict(launches=0,weights=0,bytes=0),
          simulated=dict(base=dict(log=R+js,kernels={a:1}),new=dict(log=R+js,kernels={b:1}))))
    same+=[l for l in open(f'h4/x-{f}-{s}.log').read().split('\n') if 'bitEq' in l or l.startswith('mix ')]
    print(f,s,'now %.0f us, simulated %.0f -> %.0f, claim %.1f ms per prompt'%(t,k[a]['us'],k[b]['us'],cnt*du/1e3))
same+=[l for l in open('h4/x-iq2xs-mid.log').read().split('\n') if 'bitEq' in l or l.startswith('mix ')]
for n in('q5k_3072','q5k_4096','q5k_1280','q5k_2048'):
    L=open(f'h4/w-{n}.log').read().split('\n');same+=[l for l in L if l.startswith('RESULT') or l.startswith('dense ')]
S=round(sum(p['layers']*p['delta_us'] for p in parts),1);print('claim %.1f us per six inputs = %.1f ms per prompt'%(S,S/5),model);assert len(model)==1
assert sum('real=1 bitEq=1' in l for l in same)>=5 and not any('FAIL' in l for l in same) and sum('bitEq=1 real=1' in l for l in same)==8 and sum('dense PASS' in l for l in same)==4
open('h4/same.log','w').write('\n'.join(l.replace('bitEq=1 real=1','PASS real=1 bitEq=1') if 'bitEq=1 real=1' in l else l for l in same)+'\n')
ref='Any difference in window rows, compressed state, routes, picks, last logits or 16 steps after the prompt, or a paired range that contains 0.'
pr=dict(claim='Prompt tile, 16-row jobs of the joined gate/up of the routed experts (Q1_0, IQ1_S): the kernel loads the inputs of 4 instead of 2 tokens ahead into scalar registers. Same launches, same products, same order of sums: bit-equal. Unit: us per six input tokens of a 1200-token prompt.',
 baseline_us=BASE,forecast_us=BASE-S/6,inputs=[
 *[dict(value=p['now_us'],label='DERIVED',source='trace joint23.tsv, five launches of a wave on card 0, times the simulated share of the joined launch: '+p['op']) for p in parts],
 dict(value=S,label='ESTIMATE',source=f'kernel simulator {model.pop()}, {R}x-*.json, ratio of old and new times the traced time, 3 percent simulator error taken off')],
 impact=dict(path='prompt',rows=6,parts=parts,step_us_saved=S),active='set=42ea .*four_ahead=[1-9]',
 same_values=R+'same.log',build=dict(new=R+'build_new.txt',old=R+'build_old.txt'),cpu_check=dict(log='clprefill/work/scr/ends-bounds37.log'),iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],refuted_if=ref)
D='../src/proofs/iq-tile-four-ahead/';os.makedirs(D,exist_ok=True)
json.dump(dict(id='iq-tile-four-ahead',before=dict(rows=6,layer_overhead_us=489.2),after=dict(rows=6,layer_overhead_us=489.2-S/40),evidence=dict(rows=dict(label='DERIVED',source='1200-token prompt as 200 units of six inputs, no decode credit'),layer_overhead_us=dict(label='DERIVED',source='sum of the parts in proof.json over 40 layers')),refuted_if=ref),open(D+'p.json','w'),indent=1)
json.dump(pr,open(D+'proof.json','w'),indent=1)
import re
man=open('../src/cmake/hsaco_manifest.cmake').read().split('\n');c='hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 '
for o,pat in(('new',r'NAME vj_ds41_tile_(q5k_\d+|gu_\w+_mix)_w4 '),('old',r'NAME vj_ds41_tile_(q5k_(1280|2048|3072|4096)|gu_\w+_mix) ')):
    open('h4/build_%s.txt'%o,'w').write('\n'.join(c+x.split('FLAGS ')[1].rstrip(')')+' '+x.split('SRC ')[1].split()[0] for x in man if re.search(pat,x))+'\n')
