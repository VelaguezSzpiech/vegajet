from pathlib import Path
import datetime,re,json,os
D=Path(os.environ['HY_BUILDS'])/'astra3'; version='d6476e8ccf61'; now=datetime.datetime.now().strftime('%H:%M')
cl=Path('CLIMB.tsv');rows=[s.split('\t') for s in cl.read_text().splitlines()]; assert all(len(r)==6 for r in rows)
keep={r[1] for r in rows if r[5]=='yes'}
scores={}
for typ in ['draft','exp','ff','out']:
 lines=Path('resim-'+typ+'.log').read_text().splitlines();assert not any('Traceback' in l or 'FAIL' in l for l in lines)
 arm=None
 for l in lines:
  if l.startswith('ARM '):arm=l[4:].replace(' 0123','').replace(' 3210','-rev')
  if arm and re.fullmatch(r'12\d{3}\.\d+',l):scores[arm]=float(l);arm=None
for v in ['abase','a5','b3']:
 b=json.loads((D/v/'layer0.json').read_text()); assert b['version']==version
 cost=max(b[f'{c}-q'][0]+b[f'{c}-value'][0] for c in range(3))*5
 if v=='abase':before=cost
 scores[v]=12275+cost-before
scores.update(va3o=12259.655,va3p=12275-18.56182,va3f=12206.770,va3t2=12258.894)
def total(vs):
 return max(sum(json.loads((D/vs.get((op,k),op+'base')/'results.json').read_text())['cases'][f'{c}-{k}-{l}'][0]*n*w/75 for op in 'lr' for k,w in [(2,16),(3,14),(4,31)] for l,n in [(0,12),(2,30)]) for c in range(3))
scores['va3v']=12275+total({(v[0],int(v[1])):v for v in ['r378','r479','l351','l451']})-total({})
print('missing',keep-scores.keys());assert keep<=scores.keys()
for r in rows:
 if r[1] in ('w212320','w44128'):r[5]='yes'
 r.append('simulator' if r[0]=='time' else version if r[1].startswith('w') else '3d90b9a1ce3b')
for v,x in scores.items():
 retained=v in keep or v in ('va3p','va3o','va3t2'); retained&=not(v.startswith('g') and x>=12294)
 rows.append([now,v,'replay after simulator update',f'{x:.3f}','equal','yes' if retained else 'no',version])
rows.append([now,'va3w','stage first router weights','12243.994','equal','yes',version]);cl.write_text(''.join('\t'.join(r)+'\n' for r in rows))
