"""Proof iq-tile-ced: card time that layers 20-39 no longer spend on 1,072 of 1,200 rows, from the traced critical path."""
import json,os,re,subprocess
B=5735.972481142406;F=1072/1200;SAFE=.85;path={}
for l in open('../../gate/math_engine/catalogs/critpath/pos1200_tile.txt'):
    m=re.match(r'\s+([\d.]+) us\s+[\d.]+%\s+kernel rP (\S+)',l)
    if m: path[m[2]]=float(m[1])
W={};T={};L={}
for l in open('joint23.tsv'):
    x=l.rstrip('\n').split('\t')
    if x[0]!='P' or x[2]!='0' or not 20<=int(x[1])<40: continue
    n=x[4].split('@')[0].replace('vj_ds41_tile_','');gx,gy,gz=int(x[5]),int(x[6]),3 if n=='q5k_4096' else 1;T[n]=T.get(n,0)+(int(x[11])-int(x[10]))/25;L[n]=L.get(n,0)+1
    cols=5120 if n.startswith('gu_') else 768 if n.startswith('dn_') else int(n.split('_')[1]) if re.match(r'(q5k|q8|bf16)_\d+$',n) else 0
    if cols: W[n]=W.get(n,0)+gx*gy*gz*cols
parts=[]
for n in('q5k_3072','q5k_1280','q5k_4096','gu_q1_0_k16','gu_iq1s_k16','dn_iq1s_k16','gu_q5k_k16','dn_q5k_k16','q8_5120','score','value'):
    if n not in T: print('not in the trace',n);continue
    d=round(min(path[n]/2,T[n])/20*F*SAFE/200,3); ch=dict(launches=0,weights=round(W[n]/20*F),rows=16,bytes=0) if n in W else dict(launches=1,bytes=round(763822080*67/74))
    parts.append(dict(op='prefill_ced_'+n,block=[n],layers=20,delta_us=d,mechanism='less_work',change=ch));print('%-12s path %6.1f ms, card 0 in layers 20-39 %6.1f ms, claim %5.1f ms'%(n,path[n]/1e3,T[n]/1e3,d*20/5))
S=round(sum(p['delta_us']*20 for p in parts),1);print('claim',S,'us per six =',S/5,'ms per prompt')
ref='A replay as long as the prompt changes a bit of the last logits or of the 64 steps after it, or the prompt of 1,200 tokens gets less than 20 percent faster with 128 rows. Quality is a result, not a condition: KL, top-1 and largest difference for 128, 256 and 384 rows go to the user.'
none='One card cannot run it: the shortcut cuts whole layers of the three-card prompt, changes no matrix kernel, and its quality exists only for the complete model with all 40 layers on three cards.'
pr=dict(claim='Prompt, shortcut of the causal encoder-decoder (arXiv 2609.19969, 2.2 and 3.2.2): layers 0-19 and the compressor of layer 20 run for all rows, the rest of layers 20-39 only for the last 128 rows with the local window cut at the first of them. APPROXIMATE, off by default. Unit: us per six input tokens of a 1200-token prompt.',
 baseline_us=B,forecast_us=B-S/6,inputs=[dict(value=round(1290,0),label='MEASURED',source='clpipe/work/fa24.tsv, marks: ms of layers 0-19 of the traced prompt'),dict(value=1151,label='MEASURED',source='clpipe/work/fa24.tsv, marks: ms of layers 20-39'),
  dict(value=S,label='DERIVED',source='critpath/pos1200_tile.txt: path time of eleven kernels, half of the layers, 1,072 of 1,200 rows, 15 percent taken off')],
 impact=dict(path='prompt',rows=6,parts=parts,step_us_saved=S),active=r'ced arm=[0-9]+ set=[0-9a-f]+ replay=128 ',same_values='clprefill/work/ced/same.log',build=dict(new='clprefill/work/ced/build_new.txt',old='clprefill/work/ced/build_old.txt'),
 cpu_check=dict(log='clprefill/work/scr/ends-bounds39.log'),order='clprefill/work/order/order.tsv',screen=dict(none=none),iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],refuted_if=ref)
D='stg/proofs/iq-tile-ced/';os.makedirs(D,exist_ok=True);json.dump(pr,open(D+'proof.json','w'),indent=1)
json.dump(dict(id='iq-tile-ced',before=dict(rows=6,layer_overhead_us=489.2),after=dict(rows=6,layer_overhead_us=round(max(1,489.2-S/40),3)),evidence=dict(rows=dict(label='DERIVED',source='1200-token prompt as 200 units of six inputs, no decode credit'),layer_overhead_us=dict(label='DERIVED',source='critical path of joint23.tsv, eleven kernels in layers 20-39')),refuted_if=ref),open(D+'p.json','w'),indent=1)
c='hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -DVJ_TILE_PART=%d ops/kernels/vj_ds41_iq1m_tile_ops.hip\n'
for o in('new','old'): open(f'ced/build_{o}.txt','w').write(c%1+c%2)
