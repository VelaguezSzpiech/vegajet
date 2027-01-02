"""Proof iq-tile-dot-q5k: traced time of the Q5_K launches in layers 0-19 times the simulated ratio of pack + 8-bit product."""
import json,os,collections
SIM=.03;B=5735.972481142406;R='clprefill/work/q8dot/';T=collections.Counter();N=collections.Counter()
for l in open('/srv/dev/projects/ds41-iq1m/clpipe/work/fa24.tsv'):
    x=l.rstrip('\n').split('\t')
    if x[0]=='P' and x[2]=='0' and int(x[1])%40<20: n=x[4].split('@')[0].replace('vj_ds41_tile_','');T[n]+=(int(x[11])-int(x[10]))/25;N[n]+=1
import re
CARD={m[1]:tuple(map(float,m.groups()[1:])) for m in re.finditer(r'RESULT (\S+) .*?today ([\d.]+) us, 8-bit ([\d.]+) \+ pack ([\d.]+) us',open('cards/dot1.log').read())} # MEASURED on card 0
parts=[];same=[];model=set()
for n,layers in(('q5k_3072_cut',20),('q5k_1280',20),('q5k_4096',20),('q5k_2048',18)):
    f=f'q8dot/sim-c-{n}.json';d=json.load(open(f));assert not d['rc'];model.add(d['model']);k=d['kernels'];g=lambda p:[q for q in k if q.startswith('vj_ds41_tile_'+p+'@')][0]
    a,b,p=g(n),g('q5d_cut' if n.endswith('cut') else 'q5d'),g('pack8');now=T[n]/layers;launch=max(1,round(now/k[a]['us']));sim=(k[b]['us']+k[p]['us'])/k[a]['us'];old,new,pk=CARD[n];r=(new+pk)/old
    du=now*(1-r);print('%-13s %4.1f launches, %6.0f us per layer, ratio measured %.3f, simulated %.3f, claim %5.1f ms'%(n,N[n]/layers,now,r,sim,du*layers/1e3))
    parts.append(dict(op='prefill_dot8_'+n,block=[n.replace('_cut','')],layers=layers,delta_us=round(du/200,3),mechanism=['instruction_cut'],now_us=round(now,1),change=dict(launches=launch,weights=0,bytes=0),
      probe=dict(log='clprefill/work/cards/dot1.log',delta_us=round(du,1)),card=dict(today_us=old,dot8_us=new,pack_us=pk),simulated_ratio=round(sim,3)))
    same+=[l for l in open(f'q8dot/sim-c-{n}.log') if l.startswith(('RESULT','q8dot'))]
same+=[l for l in open('q8dot/sim-c-q5k_3072.log') if l.startswith(('RESULT','q8dot'))]
assert sum('| PASS' in l for l in same)==5 and sum('q8dot PASS' in l for l in same)==5 and len(model)==1; open('q8dot/same.log','w').write(''.join(same))
S=round(sum(q['layers']*q['delta_us'] for q in parts),1);print('claim',S,'us per six =',S/5,'ms per prompt, layers 0-19 only')
ref='One card: any 8-bit value further than 2e-6 (relL2) from the independent reference, or less than 1.4 times the speed including the pack step. Whole prompt: less than 100 ms gained, or a quality against the float prompt that the user does not accept (KL, top-1 on eight texts, replay 384).'
pr=dict(approximate=True,claim='Prompt, Q5_K products of attention: inputs as 8-bit integers with one scale per 32 inputs, packed once per launch, weights as the five-bit integers they are stored as (v_dot4_i32_i8). APPROXIMATE, prompt only, off by default. Unit: us per six input tokens of a 1200-token prompt; only layers 0-19 are counted. Error of the 8-bit inputs against the float product: relL2 0.0087 on real weights and artificial activations; quality is decided by KL and top-1 of the whole prompt.',
 baseline_us=B,forecast_us=B-S/6,inputs=[*[dict(value=q['now_us'],label='MEASURED',source='clpipe/work/fa24.tsv, card 0, us per layer of layers 0-19: '+q['op']) for q in parts],
 *[dict(value=round(CARD[q['op'][13:]][0]/sum(CARD[q['op'][13:]][1:]),3),label='MEASURED',source='clprefill/work/cards/dot1.log, card 0, 11 alternating rounds: times faster with the pack step, '+q['op'][13:]) for q in parts],
 dict(value=S,label='DERIVED',source='traced time per layer times (1 - measured ratio), layers 0-19 of card 0; assumes that this card is the critical path')],
 impact=dict(path='prompt',rows=6,parts=parts,step_us_saved=S),active='RESULT q5k_[0-9a-z_]+ +n=[0-9]+ real=1',same_values=R+'same.log',build=dict(new=R+'build_new.txt',old=R+'build_old.txt'),cpu_check=dict(log=R+'same.log'),
 iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],refuted_if=ref)
D='stg/proofs/iq-tile-dot-q5k/';os.makedirs(D,exist_ok=True);json.dump(pr,open(D+'proof.json','w'),indent=1)
json.dump(dict(id='iq-tile-dot-q5k',before=dict(rows=6,layer_overhead_us=489.2),after=dict(rows=6,layer_overhead_us=round(489.2-S/40,3)),evidence=dict(rows=dict(label='DERIVED',source='1200-token prompt as 200 units of six inputs, no decode credit'),layer_overhead_us=dict(label='DERIVED',source='traced launches (fa24) times the ratio measured on one card (dot1)')),refuted_if=ref),open(D+'p.json','w'),indent=1)
c='hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 '
open('q8dot/build_new.txt','w').write(''.join(c+f'-DVJ_TD_PART={p} -DVJ_TD_H=1 ops/kernels/vj_ds41_iq1m_tile_dot.hip\n' for p in(0,1,2)))
man=open('stg/cmake/hsaco_manifest.cmake').read().split('\n');open('q8dot/build_old.txt','w').write(''.join(c+l.split('FLAGS ')[1].rstrip(')')+' '+l.split('SRC ')[1].split()[0]+'\n' for l in man if any(f'NAME vj_ds41_tile_{n} ' in l for n in('q5k_3072_cut','q5k_1280','q5k_4096','q5k_2048','q5k_3072'))))
