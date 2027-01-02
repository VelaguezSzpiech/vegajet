# mktexts2.py: the texts after the loops of load 1 (PLAN.md section 12). The split by whole books, papers and questions is that of texts.v1.json, unchanged; novels and papers now come as a task in chat form around a passage,
# two unseen ones also raw behind 1,200 words. Keeps the 8 valid texts of load 1, writes texts.json and prompts.txt (loads 2 to 5). Old books and papers: the passage starts where the old beginning started. The books fetched but not used so far go to training, their places drawn with a fixed seed.
import sys; from pathlib import Path
exec(Path(__file__).with_name('mktexts.py').read_text().split('out=[]; src=[]')[0]) # its readers of books and papers, nothing more
OLD=json.loads((H/'texts.v1.json').read_text()); by={o['name']:o for o in OLD}; KEEP=['answer1','answer3','answer5','chat1','chat3','newcode1','newcode3','newcode5','paper4']
NOVEL=['Continue this story from the point where the passage stops, in the same style. Write several paragraphs.','Retell what happens in this passage as a letter that one of the people in it writes to a relative. Invent what is needed.','Write an essay of several paragraphs about the mood, the people and the language of this passage.','Write the next scene of this story, with description and conversation.']
PAPER=['Write a review of this work as a referee would, in full paragraphs: what is convincing, what is open, what should be added.','Explain this passage to a student in the first year, in flowing text without lists.','Write the next section of this paper, in the same style.']
ASK=[('novel',f'novel{k}') for k in (14,15,16,17,18,19,20,*range(1,14))]+[('paper',f'paper{k}') for k in (6,7,8,1,2,3,4,5)]+[('question',n) for n in ('answer6','chat4','newcode6','answer2','answer4','chat2','newcode2','newcode4')]
RAW=['novel19','paper7']; LONG=1200; T1,T2,A2=128803,128804,128822
books={f'{a}: {t}':p for f in sorted((D/'pg').rglob('*-0.txt'))+[Path('/srv/dev-bulk/datasets/ds41-iq1m-clctx/pg/1661.txt')] for p,t,a in [novel(f)]}
rng=random.Random(20261227); k=20
for t in sorted(set(books)-{o['source'] for o in OLD}): # fetched, but in no part so far
    p=books[t]; ok=[i for i in range(int(len(p)*.1),int(len(p)*.85)) if len(p[i].split())>=25]; k+=1; by[f'novel{k}']=dict(name=f'novel{k}',kind='novel',part='train',source=t,paragraph=rng.choice(ok)); ASK.append(('novel',f'novel{k}'))
assert k==26 and not any(w in t for t in books for w in ('Kafka','Montgomery','Storm','Austen'))
def paragraphs(o): return books[o['source']] if o['kind']=='novel' else paper(D/'arxiv'/(o['source'].split()[1].rstrip(':')+'.txt'))
def passage(o): # whole paragraphs from the old place on, 300 words or more; a paragraph that would lead over 520 is cut at the end of a sentence
    x=''
    for q in paragraphs(o)[o['paragraph']:]:
        for s in re.split(r'(?<=[.!?”"])\s+',q) if len(enc(x+'\n\n'+q))>520 else [q]:
            if len(enc(x))>=300: return x
            x+=('\n\n' if x and s is q else ' ' if x else '')+s
    assert len(enc(x))>=120,o['name']; return x
prompts=dict(l.split(' ',2)[::2] for l in (H/'prompts.v1.txt').read_text().splitlines()); new=[]
for kind,n in ASK:
    o=by[n]
    if kind=='question': ids=list(map(int,prompts[n].split())); name,form=n,'question'
    else: k=int(re.sub(r'\D','',n)); t=(NOVEL if kind=='novel' else PAPER)[k%(4 if kind=='novel' else 3)]; ids=[0,T1]+enc(('Here is a passage from a novel.' if kind=='novel' else 'Here is a passage from a scientific paper.')+'\n\n'+passage(o)+'\n\n'+t)+[T2,A2]; name,form=n+'b',t
    new.append(dict(name=name,kind=o['kind'],part=o['part'],source=o['source'],form=form,ids=ids))
for i,n in enumerate(RAW): # nothing but the text itself, as on the scoreboard
    o=by[n]; p=paragraphs(o); a=o['paragraph'] if o['kind']=='novel' else 0; x=enc('\n\n'.join(p[a:a+200])); assert len(x)>=LONG,(n,len(x)); new.append(dict(name=f'raw{i+1}',kind='raw',part='unseen',source=o['source'],form='raw behind 1,200 words',ids=[0]+x[:LONG-1])) # with the start word, as p-trial and the others
rank=lambda o:(1 if o['kind']=='raw' else 0 if o['part']=='unseen' else 2 if o['part']=='settings' else 3); loads=[[],[],[],[]]
for r in range(4):
    for o in sorted((o for o in new if rank(o)==r),key=lambda o:(o['kind'],o['name'])): min(loads,key=len).append(o)
for i,l in enumerate(loads):
    for o in l: o['load']=i+2
order=[o for l in loads for o in l]; assert len(order)==len({o['name'] for o in order})==44 and all(len(l)==11 for l in loads) and not {f.stem for f in Path('/srv/dev/projects/ds41-iq1m/iq1s/work/caps').glob('*.cap')}&{o['name'] for o in order}
assert not any((D/'rec'/(o['name']+'.drec')).exists() for o in order),'recorded already: the texts are fixed'
(H/'prompts.txt').write_text(''.join(f"{o['name']} {len(o['ids'])} {' '.join(map(str,o['ids']))}\n" for o in order))
for o in order: o['sha']=sha(str(o['ids']).encode()); o['begin']=T.decode(o['ids'][:24]); o['end']=T.decode(o['ids'][-40:]); o['words']=len(o['ids']); del o['ids']
(H/'texts.json').write_text(json.dumps([by[n] for n in KEEP]+order,indent=1,ensure_ascii=False))
for o in order: print(o['load'],o['name'],o['part'],o['words'],o['source'][:48],'|',o['form'][:60])
