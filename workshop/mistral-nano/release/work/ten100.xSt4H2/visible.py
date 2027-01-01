import json,sys,collections as c,statistics as st
sys.path.insert(0,'../../src/tools/m5n')
from nano import Tekken,TOKENIZER
tok=Tekken(TOKENIZER);d=c.defaultdict(list);k=None
for l in open(sys.argv[1]+'.log'):
 if l.startswith('CASE '):
    _,n,v=l.split();k=(int(n),int(v))
 if l.startswith('row probe'):break
 if not k or k[1]not in [8,19,25,26] or not l.startswith('VJ_M5N_RESULT '):continue
 r=json.loads(l.split(' ',1)[1]);seq=r['ids']
 i=0
 if seq[0]==tok.special['[THINK]']:i=seq.index(tok.special['[/THINK]'])+1 if tok.special['[/THINK]'] in seq else len(seq)
 visible=sum(1 for x in seq[i:]if x!=tok.eos)
 d[k].append((i,visible,1000*visible/r['decode_ms']))
for k,a in d.items():
 print(k,len(a),'mean think incl markers', round(st.mean(e[0]for e in a),2),'visible count mean',round(st.mean(e[1]for e in a),1),'median visible rate',round(st.median(e[2]for e in a),2))
