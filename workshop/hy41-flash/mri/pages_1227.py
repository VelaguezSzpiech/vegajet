#!/usr/bin/env python3
"""pages_1227.py LOG   Settings, logs and extra tables of the three pages of 2026-12-27: writing short, writing long, reading. Run export_1227.sh."""
import sys,gzip
from build_1227 import *
S={0,1,5,9,13,17,21,25,29,33,37,41}; inv={v:k for k,v in lab.items()}; old=json.load(open(H+'decode-1226/config.json')); oldp=json.load(open(H+'prefill-1226/config.json'))
raws=sorted((k for k in Q if lab[k].endswith('raw') and not lab[k].startswith('en')),key=lambda k:H_[k,1]['lo']); short,far=raws[0],raws[-1]; FN=lab[far].split()[0]; POS=H_[far,1]['lo']
us_=lambda s:s.replace(' ','_')
def order_of(rows,path):                             # one line for each stamped group: name of its last launch, waves of all of them
    g=collections.OrderedDict()
    for c,i,k,w,l,t in rows:
        if c==0: g.setdefault(i,[]).append((k,w,l,t))
    seen=collections.Counter(); o=[]
    for v in g.values():
        k,w,l,t=v[-1]; t='expert list' if k=='vj_hy41_rows_list' else t; o.append(f"USE {v[0][0]}{'+%d'%(len(v)-1) if len(v)>1 else ''} {sum(q[1] for q in v)} - | {t} | x layer {l}")
    open(path,'w').write('\n'.join(o)+'\n'); return [us_(re.match(r'USE \S+ \d+ - \| (.*?) \|',x)[1]) for x in o]
def put(path,rows,extra=''):
    with open(path,'a') as h:
        for l,p,c,u,n in rows: h.write(f'MRI layer={l} part={p} card={c} us={u:.4f} launches={n}{extra}\n')
def table(path,head,rows):
    with open(path,'w',newline='') as h: w=csv.writer(h); w.writerow(head); w.writerows(rows)
for d in ('decode-short','decode-long','reading'):
    os.makedirs(Z+d,exist_ok=True)
    for f in os.listdir(Z+d): os.path.isfile(Z+d+'/'+f) and os.remove(Z+d+'/'+f)
W=dict(old['what']); W.update({'index_w':'attention input, second half, beside it: search query from its weights, new block stored (3 launches, one time)','index_query':'search: query scaled to 8 bits, beside it: new block packed','index_scan':'search: every block of the card scored','index_merge':'search: best 511 of all cards agreed on','far_gather':'found blocks unpacked','far_pack':'new block packed','far_store':'new block stored','q_b+k_b+norm+index_w':'attention input, second half, with the search query'})
# speeds of the release certification
names=['code','code','en','en','de','de','tool','tool','copy','copy']; n=0; cur=[]
with open(Z+'runs.log','w') as h:
    for x in gzip.open(R+'prod/work/cards/cert-live14.log.gz','rt',errors='replace'):
        m=re.match(r'case (\S+): (\d+) tokens in',x)
        if m: cur.append((m[1],int(m[2])))
    size=dict(cur); byid={c:(names[i] if i<10 else 'chat' if t<1500 else '8K' if t<9e3 else '64K' if t<9e4 else '200K' if t<3e5 else '1M') for i,(c,t) in enumerate(cur)}
    for x in gzip.open(R+'prod/work/cards/cert-live14.log.gz','rt',errors='replace'):
        m=re.match(r'MEASURED SPEC entry 0 \S+ case (\S+?):(.*)',x)
        if m and m[1] in byid: h.write(f"MEASURED SPEC entry 0 {'raw' if 'accepted 0.000 of 0.000' in m[2] else 'drafts'} case {byid[m[1]]}:{m[2]}\n")
base=dict(old,cards_dir=Z,stamp_us=None,kernels={},skip_kernel_parts=[],merge_parts={'ffn_in':'ffn_first'},waits_log=None,runs=['runs'],simulator=[],what=W,forecasts=[])
clock='1,725 / 1,140 MHz and a 200 W cap, 27 Dec 2026, build 8c872fe2 of vegajet-hy41, uncensored, room for 1,048,576 tokens'
def decode(d,c,before,page,floors):
    path=Z+d+'/trace.log'; open(path,'w').close(); put(path,M[c,1]); od=order_of(L[c,1],Z+d+'/order.txt'); o=[p for p in old['order']]
    for p in dict.fromkeys(od+[q[1] for q in M[c,1]]):
        if p not in o: i=od.index(p) if p in od else 0; prev=next((q for q in reversed(od[:i]) if q in o),o[0]); o.insert(o.index(prev)+1,p)
    f4=[(k,lab[k]) for k in Q if lab[k].endswith('drafts') and (k,4) in H_]; f4=[q for q in f4 if q[1] in (('code drafts','en drafts') if d=='decode-short' else (f'{FN} drafts',))]
    open(Z+d+'/four.log','w').close()
    for k,nm in f4: put(Z+d+'/four.log',M[k,4],f" rows=4 entry=0 case={us_(nm)}")
    X=dict(base,trace=d+'/trace.log',before=before,plain_us=H_[c,1]['plain'],plain_source=f"MEASURED: median of {H_[c,1]['bare']} steps without stamps in the same answer, taken in turns with {H_[c,1]['n']} stamped ones",order_file='order.txt',order=o,floors=dict(old['floors'],**floors),four_tokens={'log':d+'/four.log','cases':[us_(q[1]) for q in f4]},page=page); json.dump(X,open(Z+d+'/config.json','w'),indent=1); return X
open(Z+'trace9.log','w').write(open(H+'decode-1226/trace9-1row.log').read()); a,b=H_[short,1],H_[far,1]
sp={(byid_:=lab[k]):next(q for q in spec if q[0]==k) for k in Q}
decode('decode-short',short,'trace9.log',dict(sub=f'Writing one word without drafts, short text (code, positions {a["lo"]} to {a["hi"]}). Measured on the three cards at {clock}.',tiles=[[f"{a['plain']/1e3:.2f} ms",'one step without stamps'],['141-144 tok/s','raw, release tests'],['176-262 tok/s','with drafts, release tests']],compare='Before: trace9 of 26 Dec, 04:28, original weights, code and English pooled. After: today, code only. Two loads: differences under about 10 us are noise.',before_columns='The last three columns are the trace of 26 Dec, 04:28.',four='Passes that check four words at once, today.',tiles_end=[['about 151 tok/s','limit of the present structure (derived 26 Dec)']]),{})
decode('decode-long',far,'decode-short/trace.log',dict(sub=f'Writing one word without drafts at position {b["lo"]:,} to {b["hi"]:,} of a real text ({FN}). Measured on the three cards at {clock}.',tiles=[[f"{b['plain']/1e3:.2f} ms",'one step without stamps'],[f"{a['plain']/1e3:.2f} ms",'the same on short text'],[f"+{(b['plain']-a['plain'])/1e3:.2f} ms",'price of the long text']],compare='Before: short text (code). After: the long text. Same load, same program: the difference is what the search through old text costs, in the 12 layers that look back beyond 512 words.',before_columns='The last three columns are the short text.',four='Passes that check four words at once in the long text.',tiles_end=[[f"{H_[inv[n],1]['plain']/1e3:.2f} ms",'one step at '+n.split()[0]] for n in ('8K raw','200K raw') if n in inv and inv[n]!=far]),{'index_scan':round(12*(POS/4/3)*128/862e3,1)})
# reading: us a token, a batch has 64
bs=sorted({int(q['batch']) for q in pre}); lo,hi=bs[0],bs[-1]; N=64
def batch(b):                                        # the last time this batch was read
    v=[q for q in pre if int(q['batch'])==b]; per=collections.Counter(); out=[]
    for q in v: per[q['card'],q['launch']]+=1
    k=max(per.values()); cnt=collections.Counter()
    for q in v:
        cnt[q['card'],q['launch']]+=1
        if cnt[q['card'],q['launch']]==k: out.append(q)
    return out
for name,b in (('trace',hi),('before',lo)):
    s=collections.defaultdict(lambda:[0,0])
    for q in batch(b): x=s[-1 if int(q['layer'])>41 else int(q['layer']),q['part'],int(q['card'])]; x[0]+=float(q['us'])/N; x[1]+=1
    open(Z+f'reading/{name}.log','w').close(); put(Z+f'reading/{name}.log',[(l,p,c,u,k) for (l,p,c),(u,k) in s.items()])
g=collections.OrderedDict()
for q in batch(hi):
    if q['card']=='0': g.setdefault((int(q['layer']),q['part']),[]).append((q['kernel'],int(q['gx'])*int(q['gy'])*int(q['block'])//64))
open(Z+'reading/order.txt','w').write(''.join(f"USE {v[0][0]}{'+%d'%(len(v)-1) if len(v)>1 else ''} {sum(z[1] for z in v)} - | {p} | x layer {l}\n" for (l,p),v in g.items()))
o=list(dict.fromkeys(q['part'] for b in (hi,lo) for q in batch(b))); o=[p for p in oldp['order'] if p in o]+[p for p in o if p not in oldp['order']]
n0=sum(1 for q in batch(hi) if q['card']=='0'); w=collections.defaultdict(lambda:[0,0,0])
for q in batch(hi): w[q['layer'],q['part']][int(q['card'])]+=float(q['us'])/N
PL=TW[hi+1,0]*1e3/N; tot=sum(max(v) for v in w.values()); WP=dict(oldp['what']); WP.update({'index_q':'search: query from its weights','exchange_lists':'search: picks sent to the other cards','router':'router','rd+sh_gu':'routed down, shared expert gate and up','far_query':'search: queries prepared','far_score':'search: every block of the card scored for 64 words','far_pick':'search: best 511 of a card','far_exact':'search: exact scores of the picks','far_merge':'search: best 511 of all cards agreed on, waiting for the other cards included','far_attend':'attention over the found blocks','far_keys':'packed blocks: keys','far_pack':'packed blocks: written','far_store':'packed blocks: stored'})
json.dump(dict(oldp,cards_dir=Z,trace='reading/trace.log',before='reading/before.log',stamp_us=None,plain_us=round(PL,1),plain_source='MEASURED: the batch right behind it, without stamps, times on the host',floors={k:v for k,v in oldp['floors'].items() if k in o},order=o,what=WP,runs=[],forecasts=[],waits_log=None,four_tokens=None,
 page=dict(sub=f'Reading a prompt, 64 words at once: batch {hi:,} (position {hi*N:,}) of a real text. Measured on the three cards at {clock}. All times are us A WORD; times 64 gives the batch. One batch, no median, read without the breaks for heat that a long prompt normally has; the batch behind it, without stamps, gives the plain time.',tiles=[[f'{PL*N/1e3:.0f} ms','a batch of 64 here, without breaks'],[f'{TW[lo+1,0]:.0f} ms','a batch on short text'],['222 tok/s','reading 980,144 words with pauses for heat, after the fan repair of 27 Dec (179 before)'],['300 tok/s','reading 7,702 words, after the fan repair']],compare=f'Before: batch {lo} (position {lo*N:,}), still inside the first 2,048 words. After: batch {hi:,}. The difference is the price of the long text.',before_columns=f'The last three columns are batch {lo}.',four='',tiles_end=[])),open(Z+'reading/config.json','w'),indent=1)
# extra tables
table(Z+'steps.csv',['text','words_in_a_pass','positions_from','positions_to','stamped_passes','us_with_stamps','plain_passes','us_plain'],[(lab[c],r,h['lo'],h['hi'],h['n'],h['us'],h['bare'],h['plain']) for (c,r),h in H_.items()])
table(Z+'passes_all.csv',['text','words_in_a_pass','layer','part','card','us_with_stamp','launches'],[(lab[c],r,*q) for (c,r),v in M.items() for q in v])
table(Z+'launch_lists.csv',['text','words_in_a_pass','card','stamp_group','kernel','waves','layer','part'],[(lab[c],r,*q) for (c,r),v in L.items() for q in v])
table(Z+'reading_batches.csv',['batch','position','stamped','ms_on_the_host'],[(b,b*N,s_,v) for (b,s_),v in TW.items()])
table(Z+'draft_step.csv',['text','launch','kernel','card','us_with_stamp'],[(lab[c],*q) for c,v in D.items() for q in v])
table(Z+'reading_launches.csv',['batch','position','launch','layer','part','kernel','waves','card','us_with_stamp'],[(b,b*N,q['launch'],q['layer'],q['part'],q['kernel'],int(q['gx'])*int(q['gy'])*int(q['block'])//64,q['card'],q['us']) for b in bs for q in batch(b)])
print('rejoined',cuts,'not readable',len(bad),'| far text',FN,POS,'| batches',bs)
