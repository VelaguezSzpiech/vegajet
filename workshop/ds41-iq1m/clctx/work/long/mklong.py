# mklong.py: real public text of this PC (manual pages) with needles; expected answers are fixed here, before any run.
# Writes NAME.ids (int32 words), NAME.qa (one line per question: name, start of needle, end of needle | question ids | answer ids), NAME.json (readable)
import sys,gzip,json,random,re,struct,glob,hashlib
from pathlib import Path
from tokenizers import Tokenizer
T=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json'); enc=lambda s:T.encode(s,add_special_tokens=False).ids
def man(f):
    s=gzip.open(f).read().decode('utf-8','replace')
    s=re.sub(r'(?m)^[.\'].*$','',s); s=re.sub(r'\\f(\[[^]]*\]|.)|\\&|\\\|','',s); s=s.replace('\\-','-').replace('\\e','\\').replace('\\(aq',"'")
    return re.sub(r'\n{3,}','\n\n',s).strip()
files=['/usr/share/man/man1/bash.1.gz','/usr/share/man/man1/tar.1.gz']+sorted(glob.glob('/usr/share/man/man7/*.gz'))+sorted(glob.glob('/usr/share/man/man5/*.gz'))+sorted(glob.glob('/usr/share/man/man8/*.gz'))
hay=[]; seen=set(); used=[]
for f in files:
    s=man(f); h=hashlib.sha256(s.encode()).hexdigest()
    if len(s)<4000 or h in seen: continue
    seen.add(h); hay+=enc(s+'\n\n'); used.append(f)
    if len(hay)>270000: break
assert len(hay)>270000,len(hay)
W='amber falcon river copper meadow lantern harbor violet cedar granite silver orchid'.split()
place='northern warehouse|old lighthouse|city archive|mountain station|river laboratory|glass factory|harbor office|village school'.split('|')
only=sys.argv[1:]   # names to build; the texts of runs already made stay as they are
def build(name,total,starts):
    if name not in only: return
    assert not Path(name+'.ids').exists(),name+' is there already'
    rng=random.Random(41+total); qa=[]
    for place_,p in zip(place,starts):
        w=rng.sample(W,3); a=f' {w[0]} {w[1]} {rng.randrange(100,999)} {w[2]}.'
        n=enc(f'\n\nNote: the access phrase of the {place_} is'+a+'\n\n'); q=enc(f'\n\nQuestion: What is the access phrase of the {place_}?\nAnswer: The access phrase of the {place_} is')
        qa.append(dict(place=place_,start=p,end=p+len(n),answer=a,question_ids=q,answer_ids=enc(a+'\n\n')))   # with the blank line behind it: the last word is 339 ('.' + blank line), not 16 ('.')
        assert n[-len(qa[-1]['answer_ids']):]==qa[-1]['answer_ids'],place_
    # text between the needles is one running text: rebuild with a running cursor
    ids=[]; cur=0
    for r in qa:
        want=r['start']-len(ids); ids+=hay[cur:cur+want]; cur+=want; r['start']=len(ids)
        n=enc(f"\n\nNote: the access phrase of the {r['place']} is{r['answer']}\n\n"); ids+=n; r['end']=len(ids)
    want=total-len(ids); assert want>0; ids+=hay[cur:cur+want]; assert len(ids)==total
    Path(name+'.ids').write_bytes(struct.pack('<%di'%total,*ids))
    with open(name+'.qa','w') as o:
        for r in qa: o.write(f"{r['place'].replace(' ','_')} {r['start']} {r['end']} | {' '.join(map(str,r['question_ids']))} | {' '.join(map(str,r['answer_ids']))}\n")
    json.dump(dict(total=total,sha256=hashlib.sha256(Path(name+'.ids').read_bytes()).hexdigest(),sources=used,needles=qa),open(name+'.json','w'),indent=1)
    print(name,total,[(r['place'],r['start'],r['answer']) for r in qa])
build('n2k',2048,[200,700,1300])                                  # the model can do it at all, inside the tested range
build('n12k',12288,[300,4000,8200,11800])
build('n20k',20480,[300,8200,16390,20000])                       # first step over the bound of the tile
build('n262k',264192,[3000,16390,32790,65550,131090,200000,262150,263600])
build('n64k',65536,[1000,9000,16390,24000,32790,45000,57000,64900])     # 32,768: from there layers 2, 8, 14 score in groups; the last one lies in the last tile
build('n256k',262144,[3000,16390,32790,65550,110000,150000,200000,261400])
