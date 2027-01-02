#!/usr/bin/env python3
"""Compare every engine-emitted ID (including stops), plus re-encoded exact request bodies."""
from pathlib import Path
import hashlib,sys,re,json,struct,itertools
w=Path(__file__).resolve().parent
A=Path('/srv/dev/opt/vegajet-hy41/current');B=Path('/srv/dev-bulk/builds/hy41/s1227b/spd/live-candidate')
if not B.is_dir(): B=B.parents[2]/'prod/live'
sys.path.insert(0,str(A));from hy41_text import Chat,Tokenizer
for f in ('hy41_text.py','chat_template.jinja','tokenizer.json','cert.py'):
    assert (A/f).read_bytes()==(B/f).read_bytes(),f

def digest(ids):return hashlib.sha256(struct.pack(f'<{len(ids)}I',*ids)).hexdigest()

def run(key):
    n='cert-match-'+key; log=(w/'cards'/(n+'.log')).read_text(); req=(w/(n+'.jsonl')).read_text().splitlines();live=A if key.startswith('A') else B
    assert 'ready on ' in log and 'context 1048576, uncensored weights' in log
    assert 'engine ended with 0' in log and 'memory errors: none new' in log
    assert (w/'cards'/(n+'.out')).read_text().strip().endswith('PASS')
    tokenizer=Tokenizer(str(live/'tokenizer.json'));chat=Chat(str(live/'chat_template.jinja'))
    rows=re.findall(r'case ask-([a-f0-9]+): (\d+) tokens in, out: ([0-9 ]+)$',log,re.M)
    bits=re.findall(r'BITS entry 0 case ask-([a-f0-9]+): (\d+) best logits, hash ([a-f0-9]+)',log)
    assert len(req)==len(rows)==len(bits) and len(req) in (3,6),(len(req),len(rows),len(bits))
    result=[]
    for i,((rid,L,o),(bitid,bn,bh),line) in enumerate(zip(rows,bits,req)):
        q=json.loads(line);assert rid==bitid and 'messages' in q and q.get('reasoning_effort','high')=='high'
        assert q.get('drafts',True)==(i%3!=2) and 'tools' not in q and 'chat_template_kwargs' not in q
        tokens=tokenizer.encode(chat.render(q['messages'],None,'high'));assert len(tokens)==int(L),(i,len(tokens),L)
        made=list(map(int,o.split()));assert 0<len(made)<=q['max_tokens']
        if i%3==2:assert result[-1]['input']==tokens
        result.append(dict(label=('8K' if i<3 else '64K')+' '+('first','draft','raw')[i%3],request=hashlib.sha256(line.encode()).hexdigest(),input=tokens,output=made,best=[int(bn),bh],input_sha=digest(tokens),output_sha=digest(made)))
    return result

def compare(k1,k2):
    left=run(k1);right=run(k2);assert len(left)==len(right)
    rows=[]
    for a,b in zip(left,right):
        d=dict(label=a['label'],request_equal=a['request']==b['request'],best_equal=a['best']==b['best'])
        for field in ('input','output'):
            x,y=a[field],b[field];pairs=list(itertools.zip_longest(x,y));diff=[i for i,(l,r) in enumerate(pairs) if l!=r];at=diff[0] if diff else None
            d[field]=dict(lengths=[len(x),len(y)],first=at,values=None if at is None else pairs[at],unequal=len(diff),sha256=[a[field+'_sha'],b[field+'_sha']]);assert (not diff)==(x==y)
        rows.append(d);print(k1,k2,d['label'],*[f'{field}={d[field]["lengths"]} first={d[field]["first"]} values={d[field]["values"]} mismatches={d[field]["unequal"]}' for field in ('input','output')], 'request',d['request_equal'],'bits',d['best_equal'])
    verdict='EXACT' if all(not r['output']['unequal'] and not r['input']['unequal'] for r in rows) else 'NOT EXACT';print(k1,k2,verdict)
    out=dict(arms=[k1,k2],verdict=verdict,offset_base=0,rows=rows)
    path=w/f'match-{k1}-{k2}.json'
    if not path.exists():path.open('x').write(json.dumps(out,indent=2)+'\n')
    else:assert json.loads(path.read_text())==json.loads(json.dumps(out))
    return verdict
if __name__=='__main__':compare(*sys.argv[1:])
