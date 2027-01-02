"""Proof iq-tile-engram-own: engram stage of layers 1 and 14 from fa24.tsv, rebuilt with own-row products. Every row of the sum is printed."""
import json,os,re,sys,collections,struct
B=5735.972481142406;N=1200;C=112;OWN=400
M=collections.defaultdict(list);K={};P=collections.defaultdict(list)
for q in open('/srv/dev/projects/ds41-iq1m/clpipe/work/fa24.tsv'):
    v=q.rstrip('\n').split('\t')
    if v[0]=='M': M[int(v[1])].append((v[3],int(v[4])))
    elif v[0]=='C': K[int(v[1]),int(v[2])]=tuple(map(int,v[3:7]))
    elif v[0]=='P' and v[4]!='BARRIER' and int(v[1]) in (1,14): P[int(v[1]),int(v[2])].append(v)
now=[];gap=[];slow=0;copy=0;eng=0
for l in (1,14):
    lo=M[l][0][1]
    for r in range(3):
        g0,h0,g1,h1=K[l,r];f=lambda g:(h0+(int(g)-g0)*(h1-h0)/(g1-g0)-lo)/1e3
        a=sorted((f(v[10]),f(v[11]),v[4][13:],v) for v in P[l,r]);hc=next(x[0] for x in a if x[2]=='hcmix');now.append(hc)
        a=[x for x in a if x[1]<=hc+.5]; gap.append(hc-sum(x[1]-x[0] for x in a))
        by=collections.defaultdict(lambda:[0,0.])
        for x,y,n,v in a:
            if n=='q5k_2048': s=by[struct.unpack('<Q',bytes.fromhex(v[17])[16:24])[0]>>30];s[0]+=int(v[6])*16;s[1]+=y-x
            elif n=='copy': copy=max(copy,sum(y-x for x,y,n,_ in a if n=='copy'))
            elif n=='engram': eng=max(eng,sum(y-x for x,y,n,_ in a if n=='engram'))
        own=[s for s in by.values() if s[0]==OWN][0]; slow=max(slow,own[1]/own[0]) # slowest card, us per row and shard into its own memory
now=[max(now[:3]),max(now[3:])];fill=min(gap)/N # host: us per prompt row, all three shards; the cards are idle meanwhile (smallest of six, so an upper bound of nothing else)
card=re.search(r'RESULT q5k_2048 .*?today ([\d.]+) us, 8-bit ([\d.]+) \+ pack ([\d.]+) us',open('cards/dot1.log').read());old,new,pk=map(float,card.groups());d8=(new+pk)/old
def stage(rate,label):
    t=fill*3*C;chunks=[C]*(OWN//C)+[OWN%C];rows=[('host fills the first 336 rows',t)]
    prod=0;wait=0
    for i,c in enumerate(chunks):
        g=c*3*rate+(copy+eng)*c/OWN+60 # 60 us: submit and wait of one part
        h=fill*3*chunks[i+1] if i+1<len(chunks) else 0
        prod+=g;wait+=max(0,h-g);t+=max(g,h)
    rows+=[('own rows x 3 shards, copies, engram, 4 submits',prod),('cards wait for the host',wait)];print(label,*['  %-50s %7.0f us'%x for x in rows]+['  stage %44s %7.0f us'%('',t)],sep='\n');return t
print('MEASURED stage now, layers 1 and 14: %.0f %.0f us | own-memory product %.2f us per row and shard (slowest card) | host %.2f us per row | 8-bit/float %.3f'%(*now,slow,fill,d8))
f32=stage(slow,'float');d=stage(slow*d8,'8-bit (dot1 ratio)')
v={0:[],1:[]}
for q in open('cards/qual1a.log',errors='ignore'):
    m=re.search(r'ced arm=(\d).*n=1200 .*round=([1-9]).*prepare=([\d.]+)',q)
    if m: v[int(m[1])].append(float(m[3])*1e3)
med=lambda x:sorted(x)[len(x)//2]; less=med(v[0])-med(v[1]) # what 8-bit products took off `prepare`, five rounds, both layers together
now8=sum(now)-less; fl=sum(now)-2*f32; save=now8-2*d; claim=round(.8*save/200/2,1) # 80 percent of the derived gain, us per layer and six tokens
print('float: %.1f ms per prompt DERIVED: below the model error of the rule (30.4 ms), no claim'%(fl/1e3))
print('8-bit: both stages today %.1f ms (traced float stages %.1f minus %.1f measured in qual1a), new %.1f, saves %.1f DERIVED, %.1f claimed'%(now8/1e3,sum(now)/1e3,less/1e3,2*d/1e3,save/1e3,claim*400/1e3))
S=round(2*claim,1)
ref='Any difference in the last logits or the 64 following steps between two arms that differ only in switch 8000 (float and 1fe, replay 384), or, with 1fe, less than 20 ms gained on the whole 1,200-token prompt.'
pr=dict(claim='Prompt tile, engram of layers 1 and 14: every card holds all three column shards and computes its own rows only; the three partials are the same numbers and are added in the same order. Nothing crosses the link, the cards do not wait for each other, the host writes the next rows while they work. Off by default. The claim is for the prompt with 8-bit products (1fe), where the exchange limits the stage; with float products it is only half and below the error of the model. Unit: us per six input tokens of a 1200-token prompt.',
 baseline_us=B,forecast_us=B-S/6,inputs=[dict(value=round(sum(now)/2),label='MEASURED',source='clpipe/work/fa24.tsv: us from the start of layers 1 and 14 to hcmix, slowest card; hcmix waits for it on every card, so the stage is on the critical path'),
 dict(value=round(slow,2),label='MEASURED',source='fa24.tsv: us per row and shard of the products into the own memory, slowest card'),dict(value=round(fill,2),label='MEASURED',source='fa24.tsv: idle time of the cards in the stage per prompt row = host'),
 dict(value=round(less),label='MEASURED',source='clprefill/work/cards/qual1a.log, medians of five rounds: us that all 8-bit products took off the prepare phase'),dict(value=round(d8,3),label='MEASURED',source='clprefill/work/cards/dot1.log: time of q5k_2048 with 8-bit inputs and pack step against float'),dict(value=round(d),label='DERIVED',source='clprefill/work/engram/proof.log: new stage per layer with 8-bit products, rows of the sum'),dict(value=S,label='DERIVED',source='80 percent of the difference, both layers')],
 impact=dict(path='prompt',rows=6,parts=[dict(op='prefill_engram_own_rows',block=['q5k_2048'],layers=2,delta_us=claim,mechanism=['overlap','placement'])],step_us_saved=S),
 active='set=80fa',same_values='clprefill/work/engram/same.log',build=dict(new='clprefill/work/engram/build.txt',old='clprefill/work/engram/build.txt'),cpu_check=dict(log='clprefill/work/engram/cpu.log'),
 screen=json.load(open('/srv/dev/projects/ds41-iq1m/clprefill/work/stg/proofs/iq-tile-engram-own/proof.json')).get('screen'),iron_rule=[['ram-prove','--model','ds41_iq1m_tp3','--proposal','p.json']],refuted_if=ref)
D='stg/proofs/iq-tile-engram-own/';os.makedirs(D,exist_ok=True);json.dump(pr,open(D+'proof.json','w'),indent=1)
json.dump(dict(id='iq-tile-engram-own',before=dict(rows=6,layer_overhead_us=489.2),after=dict(rows=6,layer_overhead_us=round(489.2-S/40,3)),evidence=dict(rows=dict(label='DERIVED',source='1200-token prompt as 200 units of six inputs, no decode credit'),layer_overhead_us=dict(label='DERIVED',source='traced stage (fa24) minus the rebuilt stage')),refuted_if=ref),open(D+'p.json','w'),indent=1)
