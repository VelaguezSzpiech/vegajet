"""keeps.py : what the kept-word pattern says about loops, on the 16 texts of draftrec1 whose words are known (.drec: words and every step). MEASURED."""
import struct,glob,os,numpy as np
def rep(w,n=8):
    seen=set(); c=[False]*n
    for i in range(n,len(w)+0): k=tuple(w[i-n:i]); c.append(k in seen); seen.add(k)
    return np.array(c[:len(w)])
if __name__=='__main__':
    A=[]
    for f in sorted(glob.glob('/srv/dev-bulk/datasets/draft-texts/rec/*.drec')):
        b=open(f,'rb').read(); r,w,first,n,co,*_=struct.unpack('<8I',b[8:40]); ids=np.frombuffer(b,'<i4',r+w,40); W=ids[r:].tolist(); c=np.frombuffer(b,np.dtype([('p','<u4'),('k','<u4'),('s','<u8')]),co,40+4*(r+w)); s=[(int(p)-r,int(k)) for p,k,_ in c if p>=r]; R=rep(W)
        a=[k for p,k in s if p+k<=192]; ins=[k for p,k in s if R[min(p+k,len(W)-1)]]; out=[k for p,k in s if not R[min(p+k,len(W)-1)]]; run=cur=0
        for k in [k for p,k in s if p<192]: cur=cur+1 if k==6 else 0; run=max(run,cur)
        th=[R[i*64:(i+1)*64].mean() for i in range(3)]
        print(f"{os.path.basename(f)[:-5]:9s} first 192 words: repeats {R[8:192].mean():.2f} thirds {th[0]:.2f} {th[1]:.2f} {th[2]:.2f}, words/step {np.mean(a):.2f}, share of steps with 6 {np.mean([k==6 for k in a]):.2f}, longest run of 6 {run} | all: words/step inside repeats {np.mean(ins) if ins else 0:.2f} ({len(ins)} steps), outside {np.mean(out):.2f}")
