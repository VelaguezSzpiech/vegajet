"""Build proof iq-tile-launch-ends from the traced times and the two simulated versions of every launch."""
import json,os,re
R='clprefill/work/mix/';ERR=.03;BASE=5735.972481142406
J={}
for k in('q1_0-mid','iq1s-mid','q1_0-big','iq1s-big','cut'):
    if os.path.exists('mix/sim-%s.json'%k) and not json.load(open('mix/sim-%s.json'%k))['rc']: J[k]=json.load(open('mix/sim-%s.json'%k))['kernels']
def grp(jobs,lanes): return 2*(768//lanes)*jobs
parts=[];notes=[]
def add(op,block,layers,now,base,new,log,mech,change,nbase=None):
    b=sum(J[log][k]['us']*n for k,n in base.items());w=sum(J[log][k]['us']*n for k,n in new.items());d=now*(1-w/b-ERR)
    if d<=0: print('no gain',op);return
    f=R+'sim-%s.json'%log;d=min(d,b-w)
    parts.append(dict(op=op,block=block,layers=layers,delta_us=round(d/200,3),mechanism=mech,now_us=now,change=change,simulated=dict(base=dict(log=f,kernels=base),new=dict(log=f,kernels=new))))
    print('%-28s x%3d card %.0f us, simulated %.0f -> %.0f, claimed %.0f us each, %.1f ms per prompt'%(op,layers,now,b,w,d,d*layers/1e3))
W={}
for l in open('scr/mix-waves.log'):
    x=l.split()
    if x[0]=='0': W[x[1][3:],x[2]]=(int(x[4]),float(x[9]))
JOBS=dict(big=(161,37,19,17,21),mid=(80,20,9,9,12))
for f,lanes in(('q1_0',64),('iq1s',128)):
    for s,j in JOBS.items():
        if f+'-'+s not in J: print('no simulation',f,s);continue
        n,now=W[f,s];nm='vj_ds41_tile_gu_'+f
        # a layer has up to three waves; a part of the gate counts a block once per layer, so 48 waves become two parts of 24
        for part,cnt in ((('',n),) if n<=40 else (('_first',n//2),('_second',n-n//2))):
            add('prefill_gu_%s_%s%s'%(f,s,part),['gu_%s_k%d'%(f,k) for k in(16,8,4,2,1)],cnt,now,{'%s_k%d@%d'%(nm,k,grp(q,lanes)):1 for k,q in zip((16,8,4,2,1),j)},{'%s_mix@%d'%(nm,grp(sum(j),lanes)):1},f+'-'+s,'fuse_independent',dict(launches=4,weights=0,bytes=0))
P='vj_ds41_tile_';add('prefill_output_product',['q5k_3072'],80,253200/80,{P+'q5k_3072@%d'%(80*28):1,P+'q5k_3072@%d'%(80*12):1},{P+'q5k_3072_cut@%d'%(80*40):1},'cut','fewer_launches',dict(launches=1,weights=0,bytes=0))
add('prefill_bf16_router',['bf16_5120'],40,886.,{P+'bf16_5120@%d'%(6*28):1},{P+'bf16_5120_k8@%d'%(6*56):1},'cut','parallelize',dict(launches=0,weights=0,bytes=0))
S=sum(p['layers']*p['delta_us'] for p in parts);print('claim %.1f us per six inputs = %.1f ms per prompt'%(S,S/5))
ref='Any difference in window rows, compressed state, routes, picks, last logits or 16 steps after the prompt, or less than 1 percent of the whole 1200-token prompt.'
pr=dict(claim='Prompt tile: launches of one queue never overlap, so each ends with an almost empty card. Gate and up of all group sizes of a wave share one launch, and the narrow BF16 products take 8 instead of 16 tokens per group. The output product of a strip in one launch for all owners runs in the same arm without a claim: the simulator sees 50 us per strip, inside its error. Same products, same order of sums: bit-equal. delta_us is per six input tokens (prompt / 200); now_us and the simulated times are plain us per launch group on the card.',
 baseline_us=BASE,forecast_us=BASE-S/6,inputs=[
 dict(value=428,label='MEASURED',source='clprefill/work/scr/launch-ends.log, fixed ms per card over all tile launches, trace joint23.tsv'),
 dict(value=0,label='MEASURED',source='ovl1: 0 of 1,200 groups of two launches of one queue overlap'),
 dict(value=W['q1_0','big'][1],label='MEASURED',source='clprefill/work/scr/mix-waves.log, us of the five launches of a big Q1_0 wave, card 0'),
 dict(value=round(S,1),label='ESTIMATE',source='kernel simulator 8a40d2d72d96, clprefill/work/mix/sim-*.json, ratio of old and new times the traced time; big waves with the compact trace of the same model (work/simc, 0fe5a0f709ec), 3 percent simulator error taken off')],
 impact=dict(path='prompt',rows=6,parts=parts,step_us_saved=round(S,1)),active='arm=2 set=3a',
 same_values=R+'same33.log',build=dict(new=R+'build_new.txt',old=R+'build_old.txt'),cpu_check=dict(log='clprefill/work/scr/ends-bounds33.log'),iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],refuted_if=ref)
D='../src/proofs/iq-tile-launch-ends/';os.makedirs(D,exist_ok=True)
p=dict(id='iq-tile-launch-ends',before=dict(rows=6,layer_overhead_us=489.2),after=dict(rows=6,layer_overhead_us=489.2-S/40),evidence=dict(rows=dict(label='DERIVED',source='1200-token prompt as 200 units of six inputs, no decode credit'),layer_overhead_us=dict(label='DERIVED',source='sum of the parts in proof.json over 40 layers')),refuted_if=ref)
json.dump(p,open(D+'p.json','w'),indent=1);json.dump(pr,open(D+'proof.json','w'),indent=1)
open('mix/same.log','w').write(''.join(l for f in J for l in open('mix/sim-%s.log'%f) if 'bitEq' in l or l.startswith(('mix ','cut '))))
man=open('../src/cmake/hsaco_manifest.cmake').read().split('\n');c='hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 '
for o,pat in(('new',r'NAME vj_ds41_tile_(gu_\w+_mix|q5k_\w+_cut|bf16_5120_k8) '),('old',r'NAME vj_ds41_tile_(gu_(q1_0|iq1s|iq2xs)_k\d+|q5k_3072|q5k_2048|bf16_5120) ')):
    open('mix/build_%s.txt'%o,'w').write('\n'.join(c+x.split('FLAGS ')[1].rstrip(')')+' '+x.split('SRC ')[1].split()[0] for x in man if re.search(pat,x))+'\n')
