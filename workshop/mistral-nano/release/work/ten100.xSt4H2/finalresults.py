import collections as c,json,sys,statistics as st,re,math
from pathlib import Path
sys.path.insert(0,'../../src/tools/m5n')
from nano import Tekken,TOKENIZER,message
tok=Tekken(TOKENIZER);d=c.defaultdict(list);hits=c.defaultdict(list);k=None;h=None
lines=Path('finalcheck.log').read_text().splitlines(); byrank=c.defaultdict(lambda:c.defaultdict(float))
clock=None;tag=None
def bucket(name):
 name=name.split("/")[0]
 if name.startswith('vj_m5n_'):name=name[7:]
 if name in ['tile2d','ep','merge64','norm64','wave64','pure5','direct','fmv','collapse','opening','short_set'] or 'grid' in name or 'gemv' in name:return 'dense'
 if 'compact_down' in name or 'down_mix' in name:return 'down+mix'
 if 'compact_up' in name or 'stage2' in name:return 'up'
 if any(y in name for y in ('group','pick','stage1','router','plan')):return 'routing'
 if 'ar_mix' in name or 'up_lat' in name or 'row_mix' in name:return 'AR+lat'
 if 'recur' in name or 'gdp' in name:return 'GDP'
 if 'idx' in name or 'block' in name:return 'index'
 if 'attn' in name:return 'attention'
 return 'rest'
for l in lines:
 if l.startswith('ROUND '):k=tuple(map(int,l.split()[1:]))
 if l.startswith('row probe '):k=None;h=int(l.split()[-1])
 if l.startswith('CLOCKS '):k=h=None; clock=int(l.split()[-1])
 if l.startswith('ARM '):
    tag=int(l.split('rows=')[1].split()[0])
    if 'ARM wall ' in l:print('raw wall',clock,tag,l.split('wall=')[1].split('dense_bytes=')[0])
    if 'ARM profile' in l:steps=int(l.split('steps=')[1].split()[0])
 if l.startswith('path rank') and clock!=None:
    m=re.match(r'path rank (\d+)\s+(\S+)\s+(\d+) stages\s+(\d+\.\d+) us ',l)
    if m:byrank[clock,tag,int(m[1])][bucket(m[2])]+=float(m[4])*.001/steps
    h0=re.match(r'path rank (\d+): span .*? idle between stages (\d+\.\d+) us',l)
    if h0:byrank[clock,tag,int(h0[1])]['idle']+=float(h0[2])*.001/steps
 if not l.startswith('VJ_M5N_RESULT '):continue
 r=json.loads(l.split(' ',1)[1])
 if k:d[k].append(r)
 elif h!=None:
    s=message(tok,r['ids'])['content'].lower()
    hits[h].append((r['id'],[t in s for t in ('conductor','70dc','74dc')]))
if not d:sys.exit(0)
ref={r['id']:r['ids'] for r in d[0,10,256,0,0]}
groups=c.defaultdict(list)
records=[]
for (num,n,v,depth,flag),rows in d.items():
 if len(rows)!=n:continue
 rates=[];vis=[];counts=[];eq=0
 for r in rows:
    ids=r['ids'];body=ids[:-1] if ids[-1]==tok.eos else ids
    if body[:1]==[tok.special['[THINK]']]:
        end=tok.special['[/THINK]'];body=body[body.index(end)+1:] if end in body else []
    eq+=sum(x==y for x,y in zip(ids,ref[r['id']]))
    rates.append((len(ids)-1)*1000/r['decode_ms'])
    counts.append(len(body));vis.append(len(body)*1000/r['decode_ms'])
 a=(st.median(rates),min(rates),st.median(vis),min(vis),st.mean(counts),sum(len(r['ids'])-1 for r in rows)*1000/max(r['decode_ms']for r in rows),eq,sum(len(r['ids']) for r in rows))
 print('sample',num,n,v,depth,flag,*[round(x,3)for x in a])
 if depth:groups[n,v,flag].append(a)
 records.append(dict(no=num,active=n,count=v,depth=depth,exchange=flag,summary=a))
for i,rs in groups.items():print('pair',*i,'runs',len(rs),*[round(st.median(b),3) for b in zip(*rs)])
for key,x in hits.items():print('recall',key,len(x),sum(all(a[1])for a in x),len(set(e[0]for e in x)))
for key,x in sorted(byrank.items()):
 if key[1]==10:continue
 print('profile',*key,*[k+'='+str(round(x[k],3))for k in sorted(x)],'sum',round(sum(x.values()),3))
r=[json.loads(l)for l in open('finalcheck.jsonl')]
print('peak',*[round(max(v[1][k]for v in r),3)for k in range(3)],'temps',[[max(v[2][b][k]for v in r)for k in range(2)]for b in r[0][2]])
Path('finish/measured.json').write_text(json.dumps(records,indent=1))
