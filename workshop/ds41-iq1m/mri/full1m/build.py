#!/usr/bin/env python3
"""build.py : mri.html and mri-data.zip from extract.py's *.json. Files only."""
import json,glob,os,zipfile,csv,shutil,re
P='/srv/dev/projects/ds41-iq1m/'
J={}
for f in ('short.json','1m.json'):
    if os.path.exists(f): J.update(json.load(open(f)))
bad={k:v['bad'] for k,v in J.items() if 'bad' in v}; print('not read:',bad)
order=['pn1m@1047744','p1m@1047744','p-anne@1200','p-trial@1200']; T={k:J[k] for k in order if k in J and k not in bad}; has=any('@1200' in k for k in T)
names={'pn1m@1047744':'1M, novel','p1m@1047744':'1M, papers','p-anne@1200':'1,200 tokens, novel A','p-trial@1200':'1,200 tokens, novel B'}
W={'routed gate/up':('experts, first stage','The 6 chosen experts per layer and token, gate and up matrices.'),'routed Down':('experts, second stage','The same experts, down matrix.'),
'attention matrices':('attention matrices','Large matrices before and after attention (q_b, o_a, o_b), split over the cards.'),'front q_a+KV':('attention input','q_a and kv, card 0.'),'attention core':('attention itself','Every token looks at its window and the picked places.'),
'index':('search index','Finds the relevant places in the whole text.'),'shared expert':('shared expert','The one expert that always runs.'),'posts, state mix, prepare':('small in-between steps','Norms, mixing and preparation, many short launches on card 0.'),
'router, head, Engram, other':('router, output, lookup memory','Chooses the experts, turns the last state into tokens, Engram matrices.'),'copies, pushes, waits':('copies between the cards','Results, flags and lists over PCIe.'),
'RAM copy, no card works':('waiting for RAM experts','No card works while an expert is copied from RAM.'),'host: main model':('program, main model','No card works, the processor decides.'),'host: draft part':('program, drafting','Processor time around the draft model.'),'host: around':('program, start and end of step','Processor time outside both models.'),
'draft: body':('draft model, layers','The three layers of the draft model.'),'draft: head':('draft model, output','Word choice of the draft model.'),'draft: copies':('draft model, copies','')}
for t in T.values():
    for m in t['parts'].values(): assert set(m)<=set(W),set(m)-set(W)
warn={k:'This text missed the 3% limit set before the run (stamps change the step too much): '+next((r.split('with stamps')[1].split(';')[0] for r in v['rule'] if 'with stamps' in r),v['why'] or '')+'. Use its split as a hint, not as proof.' for k,v in T.items() if not v['ok']}
# replay gaps, ms a step, from the log of rank1m/replay.py
gap=[['part','time on card 0, ms','saved if at its minimum, ms','after our deduction, ms','most that could go, ms']]
on=False
for l in open(P+'clprefill/work/rank1m/replay.log'):
    if 'GAP ALONE all cards' in l: on=True; continue
    if on and 'host between' in l: break
    m=re.match(r'  (\S.*?)\s{2,}([\d. ]+)$',l)
    if on and m:
        v=list(map(float,m[2].split())); 
        if m[1]!='EVERYTHING': gap.append([W[m[1]][0],v[1],v[3],v[5],v[7]])
assert len(gap)==11,len(gap)
bud=[['case (simulated)','tok/s at 1M','hard novel alone','what it assumes'],['today',76.5,67.6,'three clean places, the novel counted twice'],['10% of wrong drafts fixed',78.7,70.0,'pass mark of the stopped training test'],['20% fixed',81.5,73.0,'in between'],['25% fixed',83.0,74.6,'upper end of our guess for full training'],['50% fixed',92.7,85.5,'far above anything we have seen']]
rep=[['text','repeats, plain','repeats, with drafts','tok/s with drafts, this pass','used as a speed?']]
for l in [x for n in ('words1m','wordsshort','words1mq') for x in open(P+f'clrace3/work/loops/{n}.out',errors='replace')]:
    m=re.match(r'MEASURED (\S+)\s+(\S+)\s+n=\d+ repeats\s+(\d+) %(.*)',l)
    if not m: continue
    if m[2]=='plain': rep.append([m[1],m[3]+'%',None,None,'no, repeats itself' if 'LOOP' in m[4] else 'yes'])
    else: rep[-1][2]=m[3]+'%'; rep[-1][3]=float(re.search(r'words/step ([\d.]+) tok/s',m[4])[1])
assert len(rep)==11,len(rep)
sb=[['version','short, plain','short, drafts','1M papers, plain','1M papers, drafts','1M novel, plain','1M novel, drafts','1M both, drafts'],['fastest version = today\'s default in the test version',75.2,84.9,68.1,88.0,68.8,76.5,81.9],['default until 26 Dec, 15:50',68.0,76.1,57.6,75.8,58.4,67.5,71.4],['default before',66.4,71.8,45.0,50.7,45.4,50.7,50.7]]
L=open(P+'clprefill/work/cards/look1h.log',errors='replace').read(); mem=[['what','card 0','card 1','card 2']]
u=dict(re.findall(r'MEASURED SPEC-MEMORY p1m@1047744 card (\d): used (\d+)',L)); fr=dict(re.findall(r'MEASURED SPEC-MEMORY p1m@1047744 card (\d): .*?left under 31.5 GiB (\d+)',L)); G=2**30
mem.append(['memory used, GiB',*[round(int(u[c])/G,2) for c in '012']]); mem.append(['still free below our limit of 31.5 GiB, MB',*[round(int(fr[c])/1e6) for c in '012']])
for n in ('look1h','short_mri1'):
    f=P+f'clprefill/work/cards/{n}.log'
    if os.path.exists(f) and (m:=re.search(r'peak memory C \[(.*?)\] junction C \[(.*?)\]',open(f,errors='replace').read())): q='1M' if n=='look1h' else 'short text'; mem.append([f'hottest memory, {q} run, °C',*map(int,m[1].split(','))]); mem.append([f'hottest chip, {q} run, °C',*map(int,m[2].split(','))])
nl=sum(s['launches'] for t in T.values() for s in t['steps']); ns=sum(len(t['steps']) for t in T.values()); nr=sum(s['ram'] for t in T.values() for s in t['steps'])
lim=['The speeds first measured with drafts, 81.9 at 1M and 84.9 on short text, are too high: two of the seven texts repeated themselves, and repeats are easy to draft. The corrected values are derived, not measured again.','The short novel B in this recording repeats itself in part (22 to 27%). Its drafts look better than on normal prose.','Both 1M texts and the short novel B passed the 3% rule set before the run. A text with a red line missed the 3% limit: a hint, not proof.','The 1M texts are long stored text with 12,288 real tokens at the end. No text of a full 1M real tokens has been read yet.','Recording makes steps slower ('+', '.join(f"{names[k]}: {re.search(r'without [0-9.]+ .([-+0-9.]+ %)',next(r for r in v['rule'] if 'with stamps' in r))[1]}" for k,v in T.items() if any('with stamps' in r for r in v['rule']))+'). Speeds for comparison are only those of the scoreboard.','Card clocks are lined up afterwards. Starts on different cards can be off by some microseconds, on card 0 by up to about 38 µs in older recordings.','Few steps compute 4 to 6 tokens at once. Their means are rough.','Minimums are calculated from bytes, arithmetic and launch starts. For the search index the minimum is too low, so its gap looks too large.','The table of possible savings comes from the recording of 17:49, one version earlier; there widths 1 to 3 come from the novel, 4 to 6 from the papers.','The stalls of our program (column "host stood still") come from the processor core that serves the desktop graphics card. This recording already has the repair: our program never ran on that core. Two late signals of another kind remained in 239 recorded steps.']
sb=[r+[x] for r,x in zip(sb,['corrected for repeats (derived)','short about 78, 1M about 76','not corrected','not corrected'])]
D=dict(rep=rep,t=T,names=names,what=W,warn=warn,gap=gap,bud=bud,sb=sb,mem=mem,lim=lim,sub=f'Test version with all speed work merged (188 expert slots per card, 8-bit matrix layout, lossless), three MI50, recorded 26 Dec 2026 (1M texts at 18:48 with the stall repair, short texts at 18:24 without it). {ns} real steps, {nl:,} launches and {nr:,} expert copies from RAM, each one recorded.',
 tiles=[['about 76 tok/s','1M, real prose, with drafts (corrected for repeats, derived)'],['68.4 tok/s','1M, real prose, plain'],['about 78 tok/s','short text, with drafts (corrected, derived)'],['75.2 tok/s','short text, plain'],[f'{nl:,}','launches recorded'],['100 tok/s','goal at 1M']])
open('mri.html','w').write(open('page.html').read().replace('/*DATA*/null',json.dumps(D,separators=(',',':')).replace('</','<\\/')))
def w(n,rows):
    with open(n,'w',newline='') as f: csv.writer(f).writerows(rows)
w('parts.csv',[['text','rows','steps','part','ms_a_step','above_minimum_ms']]+[[k,m,t['cnt'][m],b,round(v[0]/1e3,4),'' if b.startswith('draft') else round(v[1]/1e3,4)] for k,t in T.items() for m,o in t['parts'].items() for b,v in o.items()])
w('layers.csv',[['text','rows','part','layer','decided_us','above_minimum_us']]+[[k,m,*x] for k,t in T.items() for m,o in t['layers'].items() for x in o])
w('kernels.csv',[['text','kernel','part','card','rows','launches_a_step','mean_us','median_us','p95_us','max_us','sum_us_a_step']]+[[k,*x] for k,t in T.items() for x in t['kernels']])
w('saving_replay_1m.csv',gap); w('budget_100.csv',bud); w('scoreboard.csv',sb); w('repeats.csv',rep)
with zipfile.ZipFile('mri-data.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in ['parts.csv','layers.csv','kernels.csv','saving_replay_1m.csv','budget_100.csv','scoreboard.csv','repeats.csv','extract.py','build.py',*sorted(glob.glob('*.csv.gz'))]: z.write(f)
    for n in ('look1h','short_mri1'):
        if os.path.exists(P+f'clprefill/work/cards/{n}.log'): z.write(P+f'clprefill/work/cards/{n}.log',n+'.log')
    z.write(P+'clprefill/work/RANK-1M.md','RANK-1M.md'); z.write(P+'clrace3/work/BUDGET-100.md','BUDGET-100.md')
for k,t in T.items(): print(names[k],'ok' if t['ok'] else warn[k],t['cnt'])
print(ns,nl,nr,os.path.getsize('mri.html')/1e6,'MB page',os.path.getsize('mri-data.zip')/1e6,'MB zip'); print(gap[1:4])
