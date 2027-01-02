import sys; src=open('listcmp.py').read().split("raw=")[0]; exec(src)
a,b=norm(sys.argv[1]),norm(sys.argv[2]); n=0
from collections import Counter
C=Counter(); 
for i,(x,y) in enumerate(zip(a,b)):
    if x!=y:
        d=[k for k,(p,q) in enumerate(zip(x,y)) if p!=q]; C[(x[0],x[1],tuple(d))]+=1
        if n<4: n+=1; print(i,x,'\n   ',y)
print(C.most_common(8))
