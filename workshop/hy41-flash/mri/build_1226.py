#!/usr/bin/env python3
"""build_1226.py   Inputs and settings of the two exports of 2026-12-26: decode (trace9) and prefill (trace128a, per token). Reads logs only."""
import re,json,csv,collections,copy,os
R='/srv/dev/projects/hy41-flash/'; H=R+'mri/'; K=R+'draft2/work/cards/'
old=json.load(open(H+'1225/config.json'))
rx=re.compile(r'MRI (?:way=\S+ )?layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=([\d.]+)(.*)')
def rd(f): return [(int(m[1]),m[2],int(m[3]),float(m[4]),float(m[5]),dict(re.findall(r'(\w+)=(\S+)',m[6]))) for m in map(rx.search,open(f,errors='replace')) if m]
# ---- decode
D=H+'decode-1226/'
for src,dst in (('trace9','trace9-1row'),('trace6','trace6-1row')):
    with open(D+dst+'.log','w') as h:
        for l,p,c,u,n,k in rd(K+src+'.log'):
            if not k: h.write(f'MRI layer={l} part={p} card={c} us={u:.2f} launches={n:g}\n')
with open(D+'mri_passes_2_3_4_rows.csv','w',newline='') as h:
    w=csv.writer(h); w.writerow(['rows','text','layer','part','card','us_with_stamp','launches'])
    for l,p,c,u,n,k in rd(K+'trace9.log'):
        if k: w.writerow([k['rows'],k['case'],l,p,c,u,n])
ren={'vj_hy41_split_first2':'vj_hy41_split_last_t','vj_hy41_lin_beside':'vj_hy41_lin_query','vj_hy41_lin_in4':'vj_hy41_lin_in16','vj_hy41_lin_qk':'vj_hy41_lin_qk_t','vj_hy41_q8s_val':'vj_hy41_q8s_val_t','vj_hy41_argmax':'vj_hy41_argmax_t','vj_hy41_engram_rows':'vj_hy41_engram_rows_t','vj_hy41_site4_rows64':'vj_hy41_site4_send64_mix','vj_hy41_q8_row1_nb8':'vj_hy41_q8_row1_nb8_t','vj_hy41_down_unit_iq3xxs':'vj_hy41_down_sl_18','vj_hy41_down_row1_iq3s':'vj_hy41_down_sl_21','vj_hy41_down_row1_iq4xs':'vj_hy41_down_sl_23'}
with open(D+'order.txt','w') as h:
    for x in open(H+'1225/order.txt'):
        q=x.split(' ',3); n=ren.get(q[1],q[1].replace('gu_s64_','gu_s64_sl_')); h.write(' '.join([q[0],n,q[2] if n==q[1] else '0',q[3]]))
c=copy.deepcopy(old); c.update(trace='../../../mri/decode-1226/trace9-1row.log',before='../../../mri/decode-1226/trace6-1row.log',plain_us=6752,plain_source='MEASURED: trace9, passes of the plain version without stamps, code and English text, median of 813 steps on the cards',kernels={},order_file='order.txt',waits_log='trace9.log',
  runs=old['runs']+['tail1','tail2','next1','far1','far2','en31','climb11','climb21','climb22','far3','climb31','climb41','climb51','trace9','climb61','climb71','texts2','climb81','climb91'],four_tokens={'log':'trace9.log','cases':['code','en']})
c['forecasts']+=[['engram3: Engram product split over the cards','1 token',70,98,'in the base'],['engram3 for several rows','2-4 tokens',80,113,'in the draft base'],['six climber kernels for several rows','2-4 tokens',151,0,'out'],['@downrt: expert down in tiles','2-4 tokens',246,269,'in the draft base'],['@site6: code fetched ahead','2-4 tokens',137,67,'in the draft base'],['@walk8: ffn step, 8 waves','2-4 tokens',54,34,'in the draft base'],['@oneplain: plain forms in one-row passes','1-row pass',88,117,'in the draft base']]
c['page']=dict(sub='Measured on the three cards at 1,725 / 1,140 MHz and a 200 W cap, 26 Dec 2026, 04:28 (trace9), code and English text, up to about 270 tokens. Newest trace of plain decoding; the release build of the evening was not traced again. Waves shown as 0 were not recorded. * q_a+kv_a and attend+gate share the gate weights: judge them together, 1,068 us measured against a floor of 826.',
  tiles=[['147-149 tok/s','plain decoding, short text'],['143.1 tok/s','plain, from position 1,200'],['217.7 tok/s','with drafts, code'],['207.2 / 194.9 / 177.6','with drafts: tool calls / English / German']],
  compare='Before: trace6, 25 Dec 23:38, same kind of short text. After: trace9, 26 Dec 04:28. Slowest card, with stamps. Engram parts moved into other launches, so compare their sum, not single rows. Differences under about 10 us are noise.',
  before_columns='The last three columns are the version of 25 Dec, 23:38.',four='trace9, code and English, before the tiles for expert down (measured later: 269 us a round less) and three small parts (about 110).',tiles_end=[['about 151 tok/s','limit of the present structure (derived)'],['250 tok/s','goal']])
c['floors'].pop('attend+gate'); c['what'].update({'q_a+kv_a':'attention input, first half (window) + 32 gate blocks *','attend+gate':'attention itself (window) *'})
json.dump(c,open(D+'config.json','w'),indent=1)
# ---- prefill, everything per token: a batch has 128 (older trace: 64) tokens
P=H+'prefill-1226/'; T='/srv/dev-bulk/builds/hy41/ffn/'
SH=R+'ffn/work/trace128/trace128a.sheet'; rows=[]; rng=None
for l in open(SH):
    if l.startswith('== '): rng='0-383' if 'positions 0 ' in l else '1536-1919'
    m=re.match(r'  (.{34}) +(\d+)((?: +-?[\d.]+){6}) \|((?: +[\d.]+){3}) \| +([\d.]+) +([-+][\d.]+)',l)
    if m and m[1].strip() not in('sum',): rows.append([rng,m[1].strip(),int(m[2]),*map(float,m[3].split()),*map(float,m[4].split()),float(m[5]),float(m[6])])
with open(P+'prefill_blocks_us_a_token.csv','w',newline='') as h:
    w=csv.writer(h); w.writerow(['positions','block','launches_a_batch','time','bytes_floor','sums_floor','floor','gap','us_a_launch','card0','card1','card2','before_64_rows','difference']); w.writerows(rows)
for r,want in(('0-383',1764.1),('1536-1919',1918.4)):
    s=sum(x[3] for x in rows if x[0]==r); assert abs(s-want)<1.5,(r,s)
nn=lambda s:s.replace('_',' ')
mean=lambda n,i:sum(x[i] for x in rows if nn(x[1])==nn(n))/2
gapcards=[mean('between lists, start and end',i) for i in(9,10,11)]; gapold=mean('between lists, start and end',12)
seen=collections.OrderedDict()
def conv(src,dst,N,g):
    with open(P+dst,'w') as h:
        for l,p,c,u,n,_ in rd(src): h.write(f'MRI layer={l} part={p} card={c} us={u/N:.4f} launches={max(n,1):g}\n'); seen[p]=1
        for c in range(3): h.write(f'MRI layer=-1 part=between_lists card={c} us={g[c]:.4f} launches=1\n')
conv(R+'ffn/work/cards/trace128a.log','trace128a-token.log',128,gapcards); conv(R+'ffn/work/cards/trace64b.log','trace64b-token.log',64,[gapold]*3)
L=collections.OrderedDict()
for l in open(R+'ffn/work/trace128/lists/rows128all.txt'):
    if not l.startswith('D 0 0 '):
        if L: break
        continue
    q=l.split(' ',9); k,w=q[9].rsplit(' ',1)[0].split('|',1); L.setdefault((int(q[4]),w),[k,int(q[5])*int(q[6]),0]); L[int(q[4]),w][2]+=1
with open(P+'order.txt','w') as h:
    for (l,w),(k,n,z) in L.items(): h.write(f'USE {k}{"+%d"%(z-1) if z>1 else ""} {n} - | {w} | x layer {l}\n')
order=[]
for (l,w) in L:
    w=w.replace(' ','_')
    if w not in order: order.append(w)
order+=[p for p in seen if p not in order and p!='between_lists']+['between_lists']
fl={}
for p in order:
    n=p.replace('_',' '); f=mean(n,6)
    if p=='latents': f+=mean('latents sparse',6)
    if p.startswith('exchange'): f=mean('exchange (send, add, receive)',6)/2
    if p=='between_lists': f=0
    fl[p]=round(f,1)
W={'expert_up':'16 experts a token, up and gate','expert_down':'16 experts a token, down','router+rd+sh_gu':'router, routed down, shared expert gate and up','qa+gate+kv_a':'attention input, first half, and gate','out':'attention output matrix','attend':'attention itself','latents':'attention: weighted sums of the latents','k_b':'attention keys','values':'attention values','q_b':'attention queries','routed_up':'expert result back to full width','shared_down':'shared expert, down','exchange_attn':'cards exchange the attention result, waiting included','exchange_ffn':'cards exchange the ffn result, waiting included','site_attn':'mixing before attention','site_ffn':'mixing before the ffn half','engram_kv':'Engram weights','engram':'Engram mixing','engram_rows':'Engram table rows','gather':'inputs sorted by expert','combine':'expert results added','plan':'which token goes to which expert','top_16':'choice of 16 experts','between_lists':'time between launch lists, start and end','head':'output matrix, only once a prompt','kv_a':'last layer, last batch only','turn':'keys turned for attention','query_norm':'query norm','index_k':'search index keys','index_store':'search index stored'}
J=dict(model='Hy4.1 Flash, prefill',cards_dir=P,trace='trace128a-token.log',before='trace64b-token.log',plain_us=1841.25,plain_source='MEASURED: trace128a, plain passes, mean of positions 0-383 (1764.1) and 1536-1919 (1918.4)',stamp_us=0.0104,gbs=842,merge_parts={},skip_kernel_parts=[],order_file='order.txt',layer_bytes=None,floors=fl,floor_q_a=None,order=order,what=W,kernels={},runs=[],waits_log=None,four_tokens=None,
 forecasts=[[a,'64 rows' if b==64 else '128 rows',f,m,s] for a,b,f,m,s in (('relay exchange',64,198,238,'in the base'),('experts, wide reads of x',64,204,188,'in the base'),('sites, reads together',64,50,68,'in the base'),('eight products, exact pieces',64,310,319,'in the base'),('attend, way 22',64,65,41,'in the base'),('small launches',64,80,79,'in the base'),('latents + passengers',64,33,39,'in the base'),('128 rows with the sums of 64',128,295,364,'in the base'),('newest kernels at 128 rows',128,94,82,'in the base'),('experts, one launch for all tile sizes (one card)',64,115,46,'out'),('partial sums (one card)',64,55,27,'out'))],simulator=[],
 page=dict(sub='Measured on the three cards at 1,725 / 1,140 MHz and a 200 W cap, 26 Dec 2026, 17:10 (trace128a), way 31 with 128 tokens at once, mean of positions 0-383 and 1536-1919. All times are us A TOKEN; times 128 gives the batch. Launch counts are per batch, with one line for launches that run only in the last batch. The parts add up the slowest card of each step, about 50 us a token more than the batch really takes; the exact table that adds up is prefill_blocks_us_a_token.csv.',tiles=[['541.4 tok/s','prefill, steady, prompts up to 2,048'],['208 tok/s','the same morning']],
 compare='Before: 64 tokens at once (469 tok/s, trace64b, 16:29). After: 128 at once (541 tok/s). Same sums, same bits. Slowest card.',before_columns='The last three columns are the version with 64 tokens at once.',four='',tiles_end=[['about 650 tok/s','limit of the present structure with exact sums (derived)'],['1,500 tok/s','goal']]))
json.dump(J,open(P+'config.json','w'),indent=1)
