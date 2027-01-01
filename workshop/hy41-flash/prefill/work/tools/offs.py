import re,sys
s=open('/srv/dev/projects/hy41-flash/tools-hy/hdr.py').read()
s=s.replace("t=u('I');u('Q')","t=u('I');off=u('Q');L.append((off,n,tuple(d),t))").replace("g=collections","L=[];g=collections")
exec(s.split("tot=0")[0])
L.sort()
for a,b in zip(L,L[1:]):
    if '_exps' in a[1] and 'blk' in a[1]:
        n=1
        for x in a[2]: n*=x
        print(a[1],T.get(a[3],a[3])[0],'bytes per 256 weights',(b[0]-a[0])/(n/256))
