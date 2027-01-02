#!/usr/bin/env python3
"""build_1227.py [LOG]   Tables of the measuring server of 2026-12-27 (build 8c872fe2, uncensored, 1M context): one folder a page. Reads logs only."""
import re,json,csv,collections,copy,os,sys
R='/srv/dev/projects/hy41-flash/'; H=R+'mri/'; Z=H+'1227/'; LOG=sys.argv[1] if len(sys.argv)>1 else R+'prod/work/cards/mri-2.log'
head=re.compile(r'MRI rows=(\d) entry=0 case=(\S+) stamped=(\d+) positions=(\d+)\.\.(\d+) with_stamps=([\d.]+) plain=([\d.]+) of (\d+)'); line=re.compile(r'MRI layer=(-?\d+) part=(\S+) card=(\d) us=([\d.]+) launches=(\d+) rows=(\d) entry=0 case=(\S+)')
lst=re.compile(r'LIST rows=(\d) card=(\d) group=(\d+) kernel=(\S+) gx=(\d+) gy=(\d+) block=(\d+) bytes=(\d+) barrier=(\d) layer=(\d+) what=(.*?) case=(\S+)$')
H_={};M=collections.defaultdict(list);L=collections.defaultdict(list);Q=[];pre=[];spec=[];D={};DH={}; TW={}
T,cuts=re.subn(r'(?<=[^\n])\d\d:\d\d:\d\d (?:\{.*?\}|reading [^\n]*?\])\n','',open(LOG,errors='replace').read())      # messages of the server in the middle of a line of the engine
bad=[]
for x in T.split('\n'):
  try:
      if x.startswith('MRI rows='): m=head.match(x); H_[m[2],int(m[1])]=dict(n=int(m[3]),lo=int(m[4]),hi=int(m[5]),us=float(m[6]),plain=float(m[7]),bare=int(m[8])); (m[2] in Q) or Q.append(m[2])
      elif x.startswith('MRI layer='): m=line.match(x); M[m[7],int(m[6])].append((int(m[1]),m[2],int(m[3]),float(m[4]),int(m[5])))
      elif x.startswith('LIST '): m=lst.match(x.rstrip('\n')); L[m[12],int(m[1])].append((int(m[2]),int(m[3]),m[4],int(m[5])*int(m[6])*int(m[7])//64,int(m[10]),m[11]))
      elif x.startswith('PREMRI'): pre.append(dict(re.findall(r'(\w+)=(\S+)',x)))
      elif x.startswith('PREHOST'): m=re.search(r'batch=(\d+) stamped=(\d) ms=([\d.]+)',x); TW[int(m[1]),int(m[2])]=float(m[3])
      elif x.startswith('MRI DRAFT entry'): m=re.search(r'case=(\S+) steps=(\d+) host_us=([\d.]+) positions=(\d+)',x); DH[m[1]]=(int(m[2]),float(m[3]),int(m[4])); D[m[1]]=[]
      elif x.startswith('MRI DRAFT launch'): m=re.search(r'launch=(\d+) kernel=(.*?) card=(\d) us=([\d.]+) entry=\d+ case=(\S+)',x); D[m[5]].append((int(m[1]),m[2],int(m[3]),float(m[4])))
      elif x.startswith('MEASURED SPEC entry'): m=re.search(r'case (\S+): (\d+) tokens in (\d+) rounds, ([\d.]+) us per token = ([\d.]+) tok/s; accepted ([\d.]+)',x); spec.append(m.groups())
  except (TypeError,KeyError): bad.append(x[:160])
lab={}; seen=collections.Counter()
for c in Q:                                        # the texts in the order of the requests, told apart by where they start
    lo=min(v['lo'] for (k,r),v in H_.items() if k==c); raw=not any(k==c and r>1 for k,r in H_)
    n='code' if lo==33 else 'en' if lo==31 else '8K' if lo<9e3 else '200K' if lo<3e5 else '1M'; t=f"{n} {'raw' if raw else 'drafts'}"; seen[t]+=1; lab[c]=t+(f' {seen[t]}' if seen[t]>1 else '')
if __name__=='__main__':
    print('rejoined',cuts,'not readable',bad)
    for c in Q:
        for r in range(1,5):
            if (c,r) in H_:
                h=H_[c,r]; w=collections.defaultdict(lambda:[0,0,0])
                for l,p,k,u,n in M[c,r]: w[l,p][k]+=u
                print(lab[c],'rows',r,h,'sum of slowest %.0f'%sum(max(v) for v in w.values()),'card sums',[round(sum(v[k] for v in w.values())) for k in range(3)])
    S={0,1,5,9,13,17,21,25,29,33,37,41}; inv={v:k for k,v in lab.items()}
    a,b=(next(k for k in Q if lab[k]==n) for n in ('code raw',max((lab[k] for k in Q if lab[k].endswith('raw')),key=lambda s:H_[inv[s],1]['lo'])))
    def tot(c):
        w=collections.defaultdict(lambda:[0,0,0])
        for l,p,k,u,n in M[c,1]: w[p,l][k]+=u
        o=collections.Counter()
        for (p,l),v in w.items(): o[('sparse ' if l in S else 'window ' if l>=0 else 'end ')+p]+=max(v)
        return o
    x,y=tot(a),tot(b); print(lab[a],lab[b])
    for p in sorted(set(x)|set(y),key=lambda p:-abs(y[p]-x[p]))[:16]: print('%-36s %8.0f %8.0f %+8.0f'%(p,x[p],y[p],y[p]-x[p]))
    b0=collections.defaultdict(lambda:[0,0,0])
    for q in pre: b0[q['batch'],q['part']][int(q['card'])]+=float(q['us'])
    for b in sorted({q['batch'] for q in pre},key=int): n=sum(1 for q in pre if q['batch']==b); print('batch',b,n,'launch marks',{p:round(max(v)) for (bb,p),v in b0.items() if bb==b and ('far' in p or 'latent' in p or p=='attend')})
    print({lab[c]:DH[c] for c in DH}); print(spec[-2:])
