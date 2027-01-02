# suffix.py : how much can prompt lookup (suffix match, the SuffixDecoding / n-gram idea) draft on the recorded texts of the target model?
# ids = prompt + the model's own written tokens. A step drafts up to W-1 tokens from the most recent earlier occurrence of the longest matching tail (>= NMIN), target keeps the matching head + 1.
import struct,glob,os,re,collections
import numpy as np
D='/srv/dev-bulk/datasets/draft-texts/rec/'
T={}
for f in sorted(glob.glob(D+'*.drec')):
    b=open(f,'rb').read(48+4*1100000); assert b[:8]==b'VJDREC1\0'; r,w=struct.unpack('<2I',b[8:16]); T[os.path.basename(f)[:-5]]=(np.frombuffer(b,'<i4',r+w,40).tolist(),r)
def run(ids,r,W,NMIN,NMAX=16,history=()):
    seq=list(history)+ids; start=len(history)+r; idx={}
    def add(i):
        for n in range(NMIN,NMAX+1):
            if i-n+1>=0: idx[tuple(seq[i-n+1:i+1])]=i
    p=start; steps=0; drafted=0; done=0
    while p<len(seq):
        # only occurrences that END before the current tail may answer (else the lookup reads the future)
        while done<p-1: add(done); done+=1
        prop=[]
        for n in range(NMAX,NMIN-1,-1):
            j=idx.get(tuple(seq[p-n:p]))
            if j is not None: prop=seq[j+1:j+W]; break
        a=0
        while a<len(prop) and p+a<len(seq)-1 and seq[p+a]==prop[a]: a+=1
        drafted+=bool(prop)
        p+=a+1; steps+=1
    return (len(seq)-start)/steps, drafted/steps
kind=lambda n:re.match(r'[a-z]+',n)[0]
hist=[t for k,(ids,r) in T.items() for t in ids]
print('texts',len(T),'tokens written',sum(len(i)-r for i,r in T.values()),'long history tokens',len(hist))
# engine verifies at most 6 rows; the proposal claims 6-12
for W in (6,12):
    for NMIN in (2,3,5):
        R=collections.defaultdict(lambda:[0,0,0])
        for n,(ids,r) in T.items():
            g,d=run(ids,r,W,NMIN); w=len(ids)-r; e=R[kind(n)]; e[0]+=w; e[1]+=w/g; e[2]+=d*w/g
        print('W=%-2d min_match=%d  '%(W,NMIN)+'  '.join('%s: %.2f tok/step (drafts in %.0f%%)'%(k,e[0]/e[1],100*e[2]/e[1]) for k,e in sorted(R.items())))
# does a long context raise the hit rate? same texts, with all other recorded texts in front (not the text itself)
for NMIN in (3,5):
    R=collections.defaultdict(lambda:[0,0])
    for n,(ids,r) in list(T.items()):
        others=[t for k,(i2,r2) in T.items() if k!=n for t in i2]
        g,d=run(ids,r,6,NMIN,history=others); w=len(ids)-r; e=R[kind(n)]; e[0]+=w; e[1]+=w/g
    print('W=6 min_match=%d with %d other tokens of history:  '%(NMIN,len(hist))+'  '.join('%s: %.2f'%(k,e[0]/e[1]) for k,e in sorted(R.items())))
