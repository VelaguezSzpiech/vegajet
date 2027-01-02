"""Proof iq-tile-dot-gate: traced time of the expert gate/up launches and the shared expert's products in layers 0-19 times the simulated ratio of pack + 8-bit product."""
import json,os,collections
B=5735.972481142406;R='clprefill/work/q8mix/';T=collections.Counter();N=collections.Counter()
for l in open('/srv/dev/projects/ds41-iq1m/clpipe/work/fa24.tsv'):
    x=l.rstrip('\n').split('\t')
    if x[0]=='P' and x[2]=='0' and int(x[1])%40<20: n=x[4].split('@')[0].replace('vj_ds41_tile_','');T[n]+=(int(x[11])-int(x[10]))/25;N[n]+=1
same=[];model=set();ratio={}
def add(log): same.extend(l for l in open(log) if l.startswith(('RESULT','q8mix','q8jobs')))
for t in('q1_0','iq1s'):
    a=b=0
    for w,n in((1,48),(2,24)): # big and middle waves of a traced prompt, scr/mix-waves.log
        s=f'q8mix/sim-f-{t}-w{w}';d=json.load(open(s+'.json'));assert not d['rc'];model.add(d['model']);k={q.split('@')[0][13:]:v['us'] for q,v in d['kernels'].items()};a+=n*k[f'gu_{t}_mix'];b+=n*(k[f'gu_{t}_d8']+k['pack8']);add(s+'.log')
    add(f'q8mix/sim-f-{t}-w4.log');ratio[f'gu_{t}_mix']=b/a
add('q8dot/sim-d-jobs.log')
import re
for m in re.finditer(r'RESULT (\S+) .*?today ([\d.]+) us, 8-bit with pack ([\d.]+)',open('q8dot/sim-d-jobs.log').read()): ratio[m[1]+'_k16']=float(m[3])/float(m[2])
assert sum('| PASS' in l for l in same)==8 and not any('WRONG' in l or 'FAIL' in l for l in same) and len(model)==1; open('q8mix/same.log','w').write(''.join(same))
layers=20;parts=[]
for n,r in ratio.items():
    now=T[n]/layers;du=now*(1-r-.03);print('%-12s %3d launches, %6.0f us per layer, ratio %.3f, claim %5.1f ms'%(n,N[n],now,r,du*layers/1e3))
    parts.append(dict(op='prefill_dot8_'+n,block=[n.replace('_mix','_*') if n.endswith('_mix') else n],layers=layers,delta_us=round(du/200,3),mechanism=['instruction_cut'],now_us=round(now,1),change=dict(launches=1,weights=0,bytes=0),simulated_ratio=round(r,3)))
S=round(sum(q['layers']*q['delta_us'] for q in parts),1);print('claim',S,'us per six =',S/5,'ms per prompt, layers 0-19 only')
ref='One card: any 8-bit value further than 2e-6 (relL2) from the independent reference, or less than 1.4 times the speed including the pack step. Whole prompt: the five criteria in the head of clprefill/work/qual1.sh.'
D='stg/proofs/iq-tile-dot-gate/';os.makedirs(D,exist_ok=True)
json.dump(dict(approximate=True,claim='Prompt, gate and up of the routed experts (Q1_0, IQ1_S) and the shared expert (Q5_K): inputs as 8-bit integers, one scale per 32 inputs (v_dot4_i32_i8). APPROXIMATE, prompt only, off by default. Error of 8 bits against float 0.007 to 0.010 on artificial inputs; quality is decided by KL and top-1 of the whole prompt.',
 baseline_us=B,forecast_us=B-S/6,inputs=[*[dict(value=q['now_us'],label='MEASURED',source='clpipe/work/fa24.tsv, card 0, us per layer of layers 0-19: '+q['op']) for q in parts],
 dict(value=S,label='ESTIMATE',source='traced time per layer times (1 - simulated ratio - 0.03), layers 0-19 of card 0; not measured on a card yet')],
 impact=dict(path='prompt',rows=6,parts=parts,step_us_saved=S),active='RESULT (gu|dn)_[0-9a-z_]+ .*real=1',same_values=R+'same.log',build=dict(new=R+'build_new.txt',old=R+'build_old.txt'),cpu_check=dict(log=R+'same.log'),
 iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],refuted_if=ref),open(D+'proof.json','w'),indent=1)
json.dump(dict(id='iq-tile-dot-gate',before=dict(rows=6,layer_overhead_us=489.2),after=dict(rows=6,layer_overhead_us=round(489.2-S/40,3)),evidence=dict(rows=dict(label='DERIVED',source='1200-token prompt as 200 units of six inputs, no decode credit'),layer_overhead_us=dict(label='ESTIMATE',source='traced launches (fa24) times the simulated ratio')),refuted_if=ref),open(D+'p.json','w'),indent=1)
c='hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 ';man=open('stg/cmake/hsaco_manifest.cmake').read().split('\n')
def lines(names): return ''.join(c+l.split('FLAGS ')[1].rstrip(')')+' '+l.split('SRC ')[1].split()[0]+'\n' for l in man if any(f'NAME vj_ds41_tile_{n} ' in l for n in names))
open('q8mix/build_new.txt','w').write(lines(('pack8','q5d_gu','q5d_dn','gu_q1_0_d8','gu_iq1s_d8')));open('q8mix/build_old.txt','w').write(lines(('gu_q5k_k16','dn_q5k_k16','gu_q1_0_mix','gu_iq1s_mix')))
b=lambda n:f'{1/ratio[n]:.2f}x'
open(D+'PROOF.md','w').write(f'''# 8-bit inputs for the expert gate/up products of the prompt (approximate, off by default)
Q1_0: w = s (2a - 1); IQ1_S: w = v (g + o), g in 0..2. 32 inputs cost eight v_dot4_i32_i8 and four float operations per token instead of 32 multiply-adds.
One launch per wave as before (16, 8, 4, 2, 1 rows per job); rows of a wave sorted by job size, so no job crosses a packed block of 16.
SIMULATED on real weights with artificial inputs, pack step included: Q1_0 {b("gu_q1_0_mix")}, IQ1_S {b("gu_iq1s_mix")}, shared gate/up {b("gu_q5k_k16")}, shared down {b("dn_q5k_k16")}. Values against an independent reference: relL2 below 2e-6.
Claim {S/5:.0f} ms of a 1,200-token prompt in layers 0-19 (ESTIMATE until the one-card screen dot2). Not converted: expert down products, IQ2_XS.
Quality is decided by KL and top-1 of the whole prompt (clprefill/work/qual1.sh). Switch: Tile::dot8 bits 10, 20, 40, 80 (hex).
''')
