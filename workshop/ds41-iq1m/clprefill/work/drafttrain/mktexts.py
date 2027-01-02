# mktexts.py: the 44 beginnings of PLAN.md section 1, split by whole texts with a fixed seed. Writes texts.json (split, source, place, checksums), prompts.txt for --spec and SOURCES.tsv beside the downloads. Data only: nothing in the files is executed.
import re,json,random,hashlib; from pathlib import Path; from tokenizers import Tokenizer
T=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json'); enc=lambda s:T.encode(s,add_special_tokens=False).ids
H=Path(__file__).parent; D=Path('/srv/dev-bulk/datasets/draft-texts'); BEGIN=192; rng=random.Random(20261226); sha=lambda b:hashlib.sha256(b).hexdigest()[:16]
LINE=lambda s:' '.join(s.split())
BOOK={36:('The War of the Worlds','H. G. Wells'),73:('The Red Badge of Courage','Stephen Crane'),76:('Adventures of Huckleberry Finn','Mark Twain'),84:('Frankenstein','Mary Shelley'),98:('A Tale of Two Cities','Charles Dickens'),110:("Tess of the d'Urbervilles",'Thomas Hardy'),113:('The Secret Garden','Frances Hodgson Burnett'),120:('Treasure Island','Robert Louis Stevenson'),145:('Middlemarch','George Eliot'),160:('The Awakening','Kate Chopin'),174:('The Picture of Dorian Gray','Oscar Wilde'),209:('The Turn of the Screw','Henry James'),215:('The Call of the Wild','Jack London'),219:('Heart of Darkness','Joseph Conrad'),345:('Dracula','Bram Stoker'),514:('Little Women','Louisa May Alcott'),541:('The Age of Innocence','Edith Wharton'),768:('Wuthering Heights','Emily Brontë'),996:('Don Quixote','Miguel de Cervantes'),1184:('The Count of Monte Cristo','Alexandre Dumas'),1260:('Jane Eyre','Charlotte Brontë'),1661:('The Adventures of Sherlock Holmes','Arthur Conan Doyle'),2554:('Crime and Punishment','Fyodor Dostoevsky'),2600:('War and Peace','Leo Tolstoy'),2701:('Moby Dick','Herman Melville'),4300:('Ulysses','James Joyce')} # the mirror's files have no head with title and author
def novel(f):
    s=f.read_bytes().decode('utf-8','replace').replace('\r\n','\n'); a,z=re.search(r'\*\*\* ?START OF.*?\*\*\*',s),re.search(r'\*\*\* ?END OF',s); assert a and z,f
    t,w=BOOK[int(f.stem.split('-')[0])]; plain=lambda x:re.sub('[^a-z ]','',x.lower().replace('’','')); print('' if plain(t) in plain(LINE(s[:9000]).replace('-',' ')) or plain(t) in plain(LINE(s[:9000]).replace('-','')) else f'CHECK title {t} not in {f.name}: {LINE(s[a.end():a.end()+120])}',end=''); b=re.sub(r'\[Illustration.*?\]\s*','',s[a.end():z.start()],flags=re.S)
    p=[LINE(x) for x in re.split(r'\n\s*\n',b)]; return [x for x in p if x],t,w
def paper(f):
    s=f.read_text(errors='replace'); i=re.search(r'\n\s*(?:1\.?|I\.?)?\s*\n?\s*(?:Introduction|INTRODUCTION)\b',s); s=s[i.end():] if i else s; j=[m.start() for m in re.finditer(r'\n\s*(?:\d+\.?\s*)?(?:References|REFERENCES|Bibliography)\s*\n',s)]; s=s[:j[-1]] if j else s
    p=[LINE(re.sub(r'(\w)-\n(\w)',r'\1\2',x)) for x in re.split(r'\n\s*\n',s)]
    return [x for x in p if len(x.split())>=40 and x[-1] in '.:' and x[0].isupper() and sum(c.isalpha() or c in ' ,.' for c in x)>.93*len(x)]
def place(p,sep,lo,hi): # a paragraph start; the beginning is cut after BEGIN words, wherever that is
    ok=[i for i in range(int(len(p)*lo),int(len(p)*hi)) if len(p[i].split())>=25]; rng.shuffle(ok)
    for i in ok:
        x=enc(sep.join(p[i:i+60]))
        if len(x)>=BEGIN: return i,x[:BEGIN]
    raise SystemExit('no place')
out=[]; src=[]
books=sorted((D/'pg').rglob('*-0.txt'))+[Path('/srv/dev-bulk/datasets/ds41-iq1m-clctx/pg/1661.txt')]; got=[(f,)+novel(f) for f in books]
for f,p,t,a in got: src.append((f'Project Gutenberg {f.stem.split("-")[0]}',t,a,'public domain in the USA',sha(f.read_bytes())))
bad=re.compile('Kafka|Montgomery|Storm|Austen'); assert not any(bad.search(a) for _,_,_,a in got); assert len({a for *_,a in got})==len(got),'an author twice'
rng.shuffle(got)
for k,(f,p,t,a) in enumerate(got[:20]):
    i,x=place(p,'\n\n',.1,.85); out.append(dict(name=f'novel{k+1}',kind='novel',part='train' if k<13 else 'unseen',source=f'{a}: {t}',paragraph=i,ids=x))
xml=(D/'arxiv/list1.xml').read_text(errors='replace'); papers=sorted((D/'arxiv').glob('2*.txt'))
def meta(i):
    r=next(r for r in re.findall(r'<record>.*?</record>',xml,re.S) if f'<id>{i}</id>' in r); g=lambda t:LINE((re.search(f'<{t}>(.*?)</{t}>',r,re.S) or [0,''])[1]); return g('title'),', '.join(LINE(x) for x in re.findall('<keyname>(.*?)</keyname>',r)[:3]),g('license')
rng.shuffle(papers); use=[]
for f in papers:
    t,a,l=meta(f.stem); assert '/by/4.0' in l or 'zero' in l; src.append(('arXiv '+f.stem,t,a,l,sha((f.with_suffix('.pdf')).read_bytes()))); p=paper(f)
    if len(p)>=6: use.append((f,p,t))
    else: print('paper left out, too few clean paragraphs:',f.stem,len(p))
for k,(f,p,t) in enumerate(use[:8]):
    i,x=place(p,'\n\n',.05,.7); out.append(dict(name=f'paper{k+1}',kind='paper',part='train' if k<5 else 'unseen',source=f'arXiv {f.stem}: {t}',paragraph=i,ids=x))
U,A,N,E=128803,128804,128822,1
def ask(kind,name,part,turns):
    x=[0]
    for i,s in enumerate(turns): x+=[U]+enc(s)+[A,N] if i%2==0 else enc(s)+[E]
    out.append(dict(name=name,kind=kind,part=part,source='question written for this test',ids=x))
Q=json.loads((H/'questions.json').read_text())
for kind in ('answer','code','chat'):
    q=Q[kind][:]; rng.shuffle(q); n={'answer':4,'code':4,'chat':2}[kind]
    for k,t in enumerate(q): ask(kind,{'code':'newcode'}.get(kind,kind)+str(k+1),'train' if k<n else 'unseen',t if isinstance(t,list) else [t])
from collections import Counter; c=Counter((o['kind'],o['part']) for o in out); print(dict(c)); assert len(out)==44 and sum(o['part']=='train' for o in out)==28
tr=[o for o in out if o['part']=='train']; pick=[next(o for o in tr if o['kind']==k) for k in ('paper','answer','code')]+[next(o for o in tr if o['kind']=='novel')]
for o in pick: o['part']='settings' # the 4 training texts on which settings are chosen
# two loads: every kind in both; unseen texts first, training novels last: those drop out when time runs short
rank=lambda o:(0 if o['part']=='unseen' else 2 if o['kind']=='novel' and o['part']=='train' else 1,o['name']); loads=[[],[]]
for kind in ('answer','code','chat','paper','novel'):
    for part in ('unseen','settings','train'):
        for o in [o for o in out if o['kind']==kind and o['part']==part]: min(loads,key=len).append(o) if len(loads[0])!=len(loads[1]) else loads[len(out)%2].append(o)
for i,l in enumerate(loads):
    l.sort(key=rank)
    for o in l: o['load']=i+1
order=[o for l in loads for o in l]; assert len(order)==44 and len({o['name'] for o in order})==44; old={f.stem for f in Path('/srv/dev/projects/ds41-iq1m/iq1s/work/caps').glob('*.cap')}; assert not old&{o['name'] for o in order},'a name of an old recording'
if (H/'prompts.txt').exists() and any((H/'rec').glob('*.drec')): raise SystemExit('recordings exist: the texts are fixed')
(H/'prompts.txt').write_text(''.join(f"{o['name']} {len(o['ids'])} {' '.join(map(str,o['ids']))}\n" for o in order))
for o in order: o['sha']=sha(str(o['ids']).encode()); o['begin']=T.decode(o['ids'][:24]); o['words']=len(o['ids']); del o['ids']
(H/'texts.json').write_text(json.dumps(order,indent=1,ensure_ascii=False)); (D/'SOURCES.tsv').write_text('source\ttitle\tauthor\tlicence\tsha256 (16)\n'+''.join('\t'.join(r)+'\n' for r in src))
for o in order: print(o['load'],o['name'],o['part'],o['words'],o['source'][:60],'|',o['begin'][:90].replace('\n','/'))
