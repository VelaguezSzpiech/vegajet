import sys, numpy as np, difflib
B='/srv/dev-bulk/builds/hy41/draft2/bf/'
full='full' in sys.argv
for s in [x for x in sys.argv[1:] if x!='full']:
    for c in range(3):
        a=np.fromfile(f'{B}before/{s}.{c}','<u8'); b=np.fromfile(f'{B}after/{s}.{c}','<u8'); i=j=0; only=[];sub=[]
        while i<len(a) and j<len(b):
            n=min(len(a)-i,len(b)-j); d=np.nonzero(a[i:i+n]!=b[j:j+n])[0]
            if not len(d): i+=n;j+=n;break
            i+=int(d[0]);j+=int(d[0])
            if i+1<len(a) and a[i+1]==b[j]: only.append(i);i+=1
            else: sub.append(i);i+=1;j+=1
        print(s,'card',c,'launches',len(a),len(b),'only before',only[:5],len(only),'different',sub[:8],len(sub),'rest',len(a)-i,len(b)-j,*(['IDX',*only,*sub] if full else []))
