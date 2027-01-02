"""Copying from the context in whole books on this PC (Project Gutenberg, clctx's folder). Last place where the same n words stood before, the next words from there. Context = everything before the place in the book (single tokens, no title/licence). Judged: the last quarter of each book, up to 20,000 places."""
import re,sys,numpy as np; from pathlib import Path; from tokenizers import Tokenizer
T=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json'); G=Path('/srv/dev-bulk/datasets/ds41-iq1m-clctx/pg')
B=[('45','Anne','novel'),('1342','Pride','novel'),('7849','Trial','novel'),('34811','Buddenbrooks','novel'),('1661','Sherlock','stories'),('2591','Grimm','tales'),('6650','Immensee','novella'),('844','Earnest','play'),('2542','DollsHouse','play'),('9186','Nathan','play')]
def book(f):
    s=(G/(f+'.txt')).read_bytes().decode('utf-8','replace').replace('\r\n','\n'); a,z=re.search(r'\*\*\* START OF.*?\*\*\*',s),re.search(r'\*\*\* END OF',s); s=s[a.end():z.start()]
    return re.sub(r'(?<!\n)\n(?!\n)',' ',s) # lines joined: the line ends of the file are not part of the prose
def stat(X,n,start,C=None):
    last={}; use=0; h=np.zeros(6,int); e=len(X)-5
    for i in range(n if C is None else max(n,start-C),e):
        g=tuple(X[i-n:i]); j=last.get(g)
        if i>=start and j is not None:
            k=0
            while k<5 and X[j+k]==X[i+k]: k+=1
            use+=1; h[k]+=1
        last[g]=i
    N=e-start; return N,use,h
if __name__=='__main__':
    tot={}
    for f,n,kind in B:
        X=T.encode(book(f),add_special_tokens=False).ids; np.array(X,'i4').tofile(f'book_{n}.ids'); s=max(len(X)*3//4,len(X)-20005); o=[]
        for m in (2,3,4,5,6):
            N,u,h=stat(X,m,s); o.append(f'{m}: {u/N:.3f} {1-h[0]/max(1,u):.2f} {(h@np.arange(6))/max(1,u):.2f}'); t=tot.setdefault((kind,m),[0,0,np.zeros(6,int)]); t[0]+=N; t[1]+=u; t[2]+=h
        print(f'{n:13}{kind:9}{len(X):7} words | equal words before: share of places, first word right, words right |',' | '.join(o),flush=True)
    print('novels, all places together')
    for m in (2,3,4,5,6): N,u,h=tot[('novel',m)]; print(f'  {m} equal words: {u/N:.3f} of places, first word right {1-h[0]/u:.3f}; runs right of length 1..5 or more: {" ".join(f"{h[k:].sum()/N*100:.2f}%" for k in range(1,6))} of all places')
