import re,collections,statistics,sys
log=sys.argv[1] if len(sys.argv)>1 else 'work/ab_1226-042438.log'
v=collections.defaultdict(list); x=collections.defaultdict(dict); mism=collections.defaultdict(list)
mode=0;reads=-1;ndiff=0
for line in open(log):
 if line.startswith('SWITCH VJ_Q4_AR_INT8='):mode=int(line.strip().split('=')[-1] or '0')
 if line.startswith('DISK reads'):reads=int(line.split(':')[-1])
 d=re.search(r'prompt (\d+) differs at token (\d+)',line)
 if d:mism[mode,int(d[1])].append(int(d[2]));ndiff+=1
 m=re.match(r'RESULT chats=(\d+) .*step median ([0-9.]+)',line)
 if m:
  n=int(m[1]);v[n,mode].append((float(m[2]),reads)); print('arm',mode,n,'ms',m[2],'disk',reads,'differences',ndiff);ndiff=0
 if line.startswith('STEP') or line.startswith('EXACT'):print(mode,line.strip())
 m=re.search(r'^MRI layer=(\d+) part=site_(attn|moe):vj_q4_ar_(\w+) card=(\d+) us=([\d.]+).*case=(16|30)x1',line)
 if m:
  l,site,k,r,t,n=m.groups();kind='experts' if site=='moe' else 'full' if int(l)%4==3 else 'linear'
  x[int(n),mode,k,kind,int(l)][int(r)]=float(t)
for n in [30,16]:
 if v[n,0] and v[n,1]:print('warm',n,'ms old/new',v[n,0][-1],v[n,1][-1],'gain',round(v[n,0][-1][0]-v[n,1][-1][0],3))
 for mode in [0,1]:
  total=0;count=0
  for kind in ['linear','experts','full']:
   data=[z for (N,on,k,K,l),z in x.items() if n==N and mode==on and kind==K and len(z)==3]
   if not data:continue
   low=sum(min(z.values()) for z in data);total+=low;count+=len(data)
   print(n,mode,kind,len(data),'card us w stamps',*[round(statistics.mean(z[i] for z in data),2) for i in range(3)],'min',round(low/len(data),2))
  if count:print(n,mode,'sites',count,'min-card proxy us/step',round(total,1))
print('non-repeating first mismatch positions',[(k,l) for k,l in mism.items() if len(set(l))>1])
