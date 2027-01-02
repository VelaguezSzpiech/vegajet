exec(open('scenario.py').read().split('for h in (')[0])
for h in (73.3640625,78.4):
 n=round(h/(114874122240/2**30)*384)
 ranking=[]
 for t in x:
  c=collections.Counter(e for row in t[:1280] for e in row)
  ranking.append(sorted(range(384),key=lambda j:-c[j]))
 for extra,slots in [(0,36),(7,36),(0,228),(0,236)]:
  hot=[set(p[:n+extra]) for p in ranking]
  total=0; out=[]; miss=[]
  for start in range(1280,1920,128):
   cache=collections.OrderedDict(); us=num=0
   for i in range(start,start+128):
    for l in range(40):
     # cycle through layers with unique l per clone, no cross-layer hits
     j=(l+(start//128))%3
     load=[0,0,0]
     for e in x[j][i]:
      if e in hot[j]:continue
      key=l,e
      if key not in cache:
       num+=1
       if len(cache)==slots:cache.popitem(last=False)
       cache[key]=None
       for r,b in enumerate((3,2,4) if e%2 else (4,2,3)):load[r]+=b
      cache.move_to_end(key)
     us+=max(b/r for b,r in zip(load,(14.06,7.16,14.07)))*B/9000
   out.append(round(us/128,2));miss.append(num);total+=us
  print('DERIVED',h,'+fixed',extra,'slots',slots,'us',round(total/640,2),'windows',out,'miss',sum(miss))
