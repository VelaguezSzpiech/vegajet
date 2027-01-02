"""hint.py : HINT ONLY. Words per step by thirds of the first 192 written words: (a) draftrec1, where the words are known, (b) the drafted passes of the scoreboard logs, where they are not. Then p-trial without its suspected part. DERIVED."""
import struct,glob,os,re,sys,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from words import marks
def thirds(ks): # ks: kept per step -> words/step by thirds, longest run of steps with 5 or 6
    q=[[0,0] for _ in range(3)]; c=0; W=sum(ks); run=cur=0
    for k in ks: i=min(2,3*c//W); q[i][0]+=1; q[i][1]+=k; c+=k; cur=cur+1 if k>=5 else 0; run=max(run,cur)
    return [b/max(1,a) for a,b in q],run
print('(a) known words'); 
for f in sorted(glob.glob('/srv/dev-bulk/datasets/draft-texts/rec/*.drec')):
    b=open(f,'rb').read(); r,w,first,n,co=struct.unpack('<5I',b[8:28]); W=np.frombuffer(b,'<i4',r+w,40)[r:r+192].tolist(); c=np.frombuffer(b,np.dtype([('p','<u4'),('k','<u4'),('s','<u8')]),co,40+4*(r+w)); ks=[int(k) for p,k,_ in c if p>=r and p-r+k<=191]
    m=marks(W); t,run=thirds(ks); n=len(W); print(f"{os.path.basename(f)[:-5]:9s} repeats by thirds {' '.join(f'{100*sum(m[i*n//3:(i+1)*n//3])/(n/3):3.0f}' for i in range(3))} %  words/step {' '.join(f'{x:.2f}' for x in t)}  longest run of 5-6 {run}")
print('(b) scoreboard, words unknown')
for run in 'scoresh_stack scoresh_stack_r score1m_stack score1n_stack'.split():
    P=[]
    for l in open(f'/srv/dev/projects/ds41-iq1m/clprefill/work/cards/{run}.log',errors='replace'):
        m=re.match(r'SPEC STEP (dspark\S*) (\S+) s=(\d+) rows=\d keep=(\d) wall=([\d.]+)ms',l)
        if m:
            if m[3]=='1': P.append((m[2],[]))
            P[-1][1].append((int(m[4]),float(m[5])))
    for p,s in P:
        t,x=thirds([k for k,_ in s]); W=sum(k for k,_ in s); T=sum(w for _,w in s); line=f"{p:14s} words/step {' '.join(f'{y:.2f}' for y in t)}  longest run of 5-6 {x}  all {W/len(s):.2f} words/step {1000*W/T:.1f} tok/s"
        if p=='p-trial': # suspected part: from the first place on from which at least 4.5 words per step are kept to the end
            cut=next((i for i in range(len(s)-5) if all(np.mean([k for k,_ in s[j:]])>=4.5 for j in (i,)) and s[i][0]>=5),len(s)); a=s[:cut]; W=sum(k for k,_ in a); T=sum(w for _,w in a); line+=f"  | before the suspected part (first {W} words): {W/len(a):.2f} words/step {1000*W/T:.1f} tok/s"
        print(line)
