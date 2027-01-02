#!/usr/bin/env python3
"""build.py : mri.html, csv files and mri-data.zip from x.*.json (extract.py). Reads files only."""
import json,csv,glob,struct,re,collections,zipfile,time
BW=842.0 # MB per ms and card = bytes/us*1e-3
CASES=[('p1200','1,200 tokens'),('p262032','256K tokens'),('p1047920','1M tokens')]
WHAT=collections.OrderedDict([
('gate_up',('experts: gate and up','The 6 chosen experts per layer, first half (expand). Every card computes a third.')),
('down',('experts: down','The 6 chosen experts, second half (shrink back).')),
('exp_other',('experts: rest','Small helper launches of the experts.')),
('o_ab',('attention output (o_a, o_b)','Two large matrices after attention, split over the cards.')),
('q_b',('attention query (q_b)','Large matrix that makes the 64 heads.')),
('front',('attention input (q_a, kv)','Runs on card 0 only while the others wait.')),
('attn',('attention itself','Every token looks at the window and at the 512 picked rows.')),
('index',('search index','Picks 512 old rows from the whole text. Card 0 does most of it, in long texts the other cards can help.')),
('shared',('shared expert','The one expert that always runs.')),
('router',('router','Chooses the 6 experts.')),
('post',('norms, mixing, bookkeeping','Many small launches on card 0.')),
('engram',('Engram','Two matrices per card for the looked-up memory rows, at the start of the step.')),
('head',('output matrix','Turns the last state into scores for 129,280 tokens.')),
('copy',('copies','Task lists and results over PCIe.')),
('send',('sending','Results and flags to the other cards and the host.')),
('flag',('waiting for another card','A card is done and waits for the flag of another one.')),
('wait',('starting after a wait','The rest of a wait launch after the flag has arrived.')),
('host',('processor','The processor starts the experts after the router, and the end of the step.')),
('gap',('gaps between launches','Nothing runs on the card that decides the time.'))])
def gguf():
    t=[]
    rd=lambda f,x:struct.unpack('<'+x,f.read(struct.calcsize('<'+x)))
    def s(f): return f.read(rd(f,'Q')[0]).decode()
    def val(f,y):
        if y==8: return s(f)
        if y==9:
            e,n=rd(f,'IQ'); return [val(f,e) for _ in range(n)]
        return rd(f,{0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[y])[0]
    for p in sorted(glob.glob('/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*.gguf')):
        with open(p,'rb') as f:
            f.read(4); _,nt,nk=rd(f,'IQQ')
            for _ in range(nk): s(f); val(f,rd(f,'I')[0])
            info=[]
            for _ in range(nt): n=s(f); d=rd(f,'%dQ'%rd(f,'I')[0]); y,o=rd(f,'IQ'); info.append((n,y,d,o))
            st=(f.tell()+31)//32*32; f.seek(0,2); e=f.tell()-st; info.sort(key=lambda x:x[3])
            for i,(n,y,d,o) in enumerate(info): t.append((n,y,d,(info[i+1][3] if i+1<len(info) else e)-o))
    return t
T=gguf(); FMT={16:'IQ2_XXS',17:'IQ2_XS',19:'IQ1_S',29:'IQ1_M',41:'Q1_0',13:'Q5_K',30:'BF16',8:'Q8_0'}
lay=collections.defaultdict(dict)
for n,y,d,b in T:
    m=re.match(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight',n)
    if m: lay[int(m[1])][m[2]]=(FMT.get(y,str(y)),b/384/1e6)
tot=lambda rx:sum(b for n,_,_,b in T if re.search(rx,n))/1e6
GU=sum(lay[l]['gate'][1]+lay[l]['up'][1] for l in lay); DN=sum(lay[l]['down'][1] for l in lay)
def floors(rows):
    e=6 if rows==1 else 22   # distinct experts of six rows: assumption of the floor table in GAPS.md
    f={'gate_up':GU*e/3,'down':DN*e/3,'q_b':tot(r'attn_q_b\.weight')/3 - tot(r'indexer\.attn_q_b')/3,'o_ab':tot(r'attn_output_[ab]\.weight')/3,'shared':tot(r'_shexp')/3,'front':tot(r'blk\.\d+\.attn_(q_a|kv)\.weight'),'router':tot(r'ffn_gate_inp'),'head':tot(r'^output\.weight')/3,'engram':tot(r'engram_kv')/3}
    return {k:round(v/BW*1000,1) for k,v in f.items()}
D=dict(cases={},what={k:list(v) for k,v in WHAT.items()},made=time.strftime('%d %b %Y, %H:%M'))
log=open('/srv/dev/projects/ds41-iq1m/main/work/cards/comb2.log',errors='replace').read()
for p,name in CASES:
    for m in (1,6):
        x=json.load(open(f'x.{p}.m{m}.json')); x['name']=name; x['floor']=floors(m)
        a=[re.search(rf'MEASURED ARM m={m} pos={p[1:]} arm={i} .*?median=([\d.]+)',log) for i in (0,1)]
        x['plain']=[float(v[1]) for v in a]
        w=re.findall(rf'MEASURED WALK m={m} pos=(\d+) steps=(\d+) mean=([\d.]+) .*?experts from RAM ([\d.]+) per step.*?wait (\d+) us',log)
        near=[v for v in w if 0<=int(v[0])-int(p[1:])<=192]; assert len(near)==2,near
        x['walk']=[[float(v[2]),float(v[3]),int(v[4])] for v in near]
        D['cases'][f'{p}.{m}']=x
exp=[]
x=D['cases']['p1200.1']
for l in sorted(lay):
    t={c:max(sum(v[8] for v in x['launches'] if v[0]==r and v[1]==l and v[5]==c) for r in (0,1,2)) for c in ('gate_up','down')}
    g=(lay[l]['gate'][1]+lay[l]['up'][1])*2; d=lay[l]['down'][1]*2   # 6 experts / 3 cards
    f=lay[l]['gate'][0]+('' if lay[l]['gate'][0]==lay[l]['up'][0] else '+'+lay[l]['up'][0])
    exp.append([l,f,lay[l]['down'][0],round(t['gate_up'],1),round(t['down'],1),round(g,2),round(d,2),round(g/t['gate_up']*1e3) if t['gate_up'] else None,round(d/t['down']*1e3) if t['down'] else None])
D['exp']=exp
D['speeds']=[
['Plain decode','1,200 tokens',83.0,'comb2, 96 new steps','2026-12-25 21:24, all switches on'],
['Plain decode','256K tokens',73.1,'comb2, 96 new steps','context filled with repeated rows; 63.1 before'],
['Plain decode','1M tokens',68.4,'comb2, 96 new steps','context filled with repeated rows; 54.4 before'],
['Plain decode','12K tokens, prose (papers)',69.3,'prose_p12k, 191 tokens','3.4 experts per token from RAM'],
['Decode with drafts','12K tokens, prose (papers)',86.4,'prose_p12k, 191 tokens','today\'s drafts'],
['Decode with drafts','12K tokens, prose (papers)',87.7,'prose_p12k, 191 tokens','shorter word choice, not in the test version yet'],
['Decode with drafts','12K tokens, man pages',87.5,'long3_m12k, 191 tokens','plain 76.4'],
['Prefill, normal math','1,200 tokens',656.8,'qual3, 4 rounds','shortcut on, last 384 tokens in full'],
['Prefill, normal math','4,032 tokens',800.8,'qual3, one pass','same'],
['Prefill, normal math','17,920 tokens',880,'tile20a, 14 blocks','cards only, without cooling breaks and disk; exactness test not passed yet'],
['Prefill, precise 8-bit','1,200 tokens',927.6,'qual3, 4 rounds','off by default, quality not passed yet'],
['Prefill, precise 8-bit','4,032 tokens',1145.5,'qual3, one pass','off by default, quality not passed yet']]
D['prefill']=[['part','normal math, 1,200','precise 8-bit, 1,200','normal math, 4,032','precise 8-bit, 4,032'],
['experts',874.4,559.6,2262.4,1416.4],['attention',587.9,376.2,1728.7,1109.2],['prepare',211.3,202.6,573.5,534.7],['router',113.7,114.4,316.6,317.5],['search index',34.1,33.1,130.4,118.3],['output matrix',1.9,1.9,1.9,1.9],['whole prompt, ms',1823.4,1287.7,5035.2,3519.7]]
def w(n,h,rows):
    with open(n,'w',newline='') as f: c=csv.writer(f); c.writerow(h); c.writerows(rows)
w('mri_launches.csv',['tokens','rows','card','layer','phase','number','kernel','part','start_us','length_us','own_work_us'],[(p[1:],m,*v[:4],*v[4:]) for p,_ in CASES for m in (1,6) for v in D['cases'][f'{p}.{m}']['launches']])
w('mri_parts.csv',['tokens','rows','part','path_us','floor_us','own_work_card0_us','own_work_card1_us','own_work_card2_us'],[(p[1:],m,k,round(x['path'].get(k,0),1),x['floor'].get(k,''),*[round(sum(v[8] for v in x['launches'] if v[0]==r and v[5]==k),1) for r in (0,1,2)]) for p,_ in CASES for m in (1,6) for x in [D['cases'][f'{p}.{m}']] for k in WHAT if k in x['path']])
w('mri_path_layers.csv',['tokens','rows','part','layer','path_us'],[(p[1:],m,*v) for p,_ in CASES for m in (1,6) for v in D['cases'][f'{p}.{m}']['pl']])
w('mri_path_detail.csv',['tokens','rows','part','detail','path_us'],[(p[1:],m,*v) for p,_ in CASES for m in (1,6) for v in D['cases'][f'{p}.{m}']['why']])
w('mri_experts.csv',['layer','gate_up_format','down_format','gate_up_us','down_us','gate_up_MB_a_card','down_MB_a_card','gate_up_GBs','down_GBs'],exp)
w('speeds.csv',['kind','text','tok_s','source','note'],D['speeds']); w('prefill.csv',D['prefill'][0],D['prefill'][1:])
open('mri.html','w').write(open('page.html').read().replace('/*DATA*/null',json.dumps(D,separators=(',',':')).replace('</','<\\/')))
for k,x in D['cases'].items(): print(k,'step',x['step'],'path',round(sum(x['path'].values())),'plain',x['plain'],'walk',x['walk'],'floor',round(sum(x['floor'].values())))
missing={v[5] for x in D['cases'].values() for v in x['launches']}|{k for x in D['cases'].values() for k in x['path']}; assert missing<=set(WHAT),missing-set(WHAT)
x=D['cases']['p1200.1']; print(sorted([(k,round(v),x['floor'].get(k)) for k,v in x['path'].items()],key=lambda z:-z[1])); print(exp[0],exp[39],exp[17])
with zipfile.ZipFile('mri-data.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in ('mri_launches.csv','mri_parts.csv','mri_path_layers.csv','mri_path_detail.csv','mri_experts.csv','speeds.csv','prefill.csv','extract.py','build.py','page.html'): z.write(f)
    z.write('/srv/dev/projects/ds41-iq1m/main/work/cards/comb2.log','comb2.log')
