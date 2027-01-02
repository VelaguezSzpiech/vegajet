"""Build proof iq-tile-share64 (dense Q5_K, weights unpacked once for 64 tokens) from the traced times and the simulated modules of pre36."""
import json,os,re,glob
ERR=.03;BASE=5735.972481142406;P='vj_ds41_tile_';R='clprefill/work/sh/';parts=[];model=set();now={}
for l in open('joint23.tsv'):
    x=l.split('\t')
    if x[0]=='P' and x[2]=='0': now.setdefault((x[4].split('@')[0],int(x[6])),[]).append((int(x[11])-int(x[10]))/25)
for new,old,tok,js in(('q5k_3072','q5k_3072',448,(28,)),('q5k_4096','q5k_4096',608,(37,38)),('q5k_1280','q5k_1280',608,(37,38)),('q5k_gu','gu_q5k_k16',448,(28,)),('q5k_dn','dn_q5k_k16',448,(28,))):
    v=[t for j in js for t in now[P+old,j]];per=len(v)//40;assert len(v)==40*per and per,(new,len(v));t=sum(v)/40
    js_=f'f-{new}-{tok}.json';d=json.load(open('sh/'+js_));assert not d['rc'];model.add(d['model']);k=d['kernels']
    a=[q for q in k if q.startswith(P+old+'@')][0];b=[q for q in k if q.startswith(P+new+'_s64@')][0]
    g=1-k[b]['us']/k[a]['us']-ERR;du=min(t*g,per*(k[a]['us']-k[b]['us']));print(new,tok,'%d per layer, now %.0f us each, simulated %.0f -> %.0f, claim %.1f ms per prompt'%(per,t/per,k[a]['us'],k[b]['us'],40*du/1e3))
    parts.append(dict(op='prefill_'+new,block=[old],layers=40,delta_us=round(du/200,3),mechanism='compute_once',now_us=round(t,1),change=dict(launches=0,weights=0,bytes=0),
      simulated=dict(base=dict(log=R+js_,kernels={a:per}),new=dict(log=R+js_,kernels={b:per}))))
same=[l for f in sorted(glob.glob('sh/f-*.log')) for l in open(f).read().split('\n') if l.startswith(('MEASURED','dense ','FAIL'))]
assert not any('FAIL' in l for l in same);open('sh/same.log','w').write('\n'.join(same)+'\n')
S=round(sum(p['layers']*p['delta_us'] for p in parts),1);print('claim %.1f us per six inputs = %.1f ms per prompt'%(S,S/5),model);assert len(model)==1 and S>=200
ref='Any difference in window rows, compressed state, routes, picks, last logits or 16 steps after the prompt, or a paired range that contains 0.'
pr=dict(claim='Prompt tile, dense Q5_K products of attention and the shared expert: four waves of a group work on the same 64 weight rows with 16 tokens each. Each wave unpacks a quarter of the next 32 weights per row into local memory, all four read them back, one barrier per 32 inputs, two buffers. A weight is unpacked once for 64 tokens instead of once for 16. Same products, same order of sums: bit-equal. Unit: us per six input tokens of a 1200-token prompt.',
 baseline_us=BASE,forecast_us=BASE-S/6,inputs=[dict(value=p['now_us'],label='MEASURED',source='trace joint23.tsv, card 0, us per layer of '+p['block'][0]) for p in parts]+[
 dict(value=S,label='ESTIMATE',source=f'kernel simulator {model.pop()}, {R}f-*.json, ratio of old and new times the traced time, 3 percent simulator error taken off')],
 impact=dict(path='prompt',rows=6,parts=parts,step_us_saved=S),active='set=42ea .*share=[1-9]',
 same_values=R+'same.log',build=dict(new=R+'build_new.txt',old=R+'build_old.txt'),cpu_check=dict(log='clprefill/work/scr/ends-bounds37.log'),iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],refuted_if=ref)
D='../src/proofs/iq-tile-share64/';os.makedirs(D,exist_ok=True)
json.dump(dict(id='iq-tile-share64',before=dict(rows=6,layer_overhead_us=489.2),after=dict(rows=6,layer_overhead_us=489.2-S/40),evidence=dict(rows=dict(label='DERIVED',source='1200-token prompt as 200 units of six inputs, no decode credit'),layer_overhead_us=dict(label='DERIVED',source='sum of the parts in proof.json over 40 layers')),refuted_if=ref),open(D+'p.json','w'),indent=1)
json.dump(pr,open(D+'proof.json','w'),indent=1)
man=open('../src/cmake/hsaco_manifest.cmake').read().split('\n');c='hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 '
for o,pat in(('new',r'NAME vj_ds41_tile_q5k_\w+_s64 '),('old',r'NAME vj_ds41_tile_(q5k_(1280|2048|3072|4096)|gu_q5k_k16|dn_q5k_k16) ')):
    open('sh/build_%s.txt'%o,'w').write('\n'.join(c+x.split('FLAGS ')[1].rstrip(')')+' '+x.split('SRC ')[1].split()[0] for x in man if re.search(pat,x))+'\n')
