"""diff.py: raw line by line differences of the recorded lists, nothing normalised; then which single explanation covers every differing field."""
import re,sys,collections
L='/srv/dev-bulk/builds/ds41-iq1m-clrace3/audit_dec1/l/'
for k in ('1200.1','1200.6','1047744.1','1047744.6'):
    for x,a,b in (('none','stag','cand_s'),('live','stag','cand_s'),('ship','chat5','cand'),('shipp8','chat5','cand'),('comb','draft8','cand3')):
        for e in ('.tsv','.tsv.buf'):
            p,q=[open(f'{L}{k}.{x}.{w}{e}').read().split('\n') for w in (a,b)]
            if len(p)!=len(q): print(k,x,e,'NUMBER OF LINES',len(p),len(q)); continue
            d=[(i,u,v) for i,(u,v) in enumerate(zip(p,q)) if u!=v]; c=collections.Counter(); ex={}; other=[]
            for i,u,v in d:
                f=[(s,t) for s,t in zip(re.split(r'[\t ,|]',u),re.split(r'[\t ,|]',v)) if s!=t]
                for s,t in f:
                    m=re.fullmatch(r'(.*?d\d+)n(\d+)(.*)',s); n=re.fullmatch(r'(.*?d\d+)n(\d+)(.*)',t)
                    key=(f'counter {m[1]} {int(n[2])-int(m[2]):+d}' if m and n and m[1]==n[1] and m[3]==n[3] else f'{u.split(chr(9))[0][:14]}/{u.split(chr(9))[1][:26] if chr(9) in u else ""}')
                    c[key]+=1; ex.setdefault(key,(i,s[:90],t[:90]))
            print(k,x,e,len(p),'lines,',len(d),'differ',dict(c)); 
            for key,v in list(ex.items())[:6]: print('    ',key,v)
