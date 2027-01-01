import struct,glob,os,numpy as np,sys
tok=None
try:
    import tokenizers
    for p in ('/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/tokenizer.json',*glob.glob('/srv/ai/**/deepseek*/tokenizer.json')): 
        if os.path.exists(p): tok=tokenizers.Tokenizer.from_file(p); break
except Exception as e: print(e)
def loop(w,n=8):  # share of places whose last n words stood before inside the written part
    seen=set(); c=0
    for i in range(n,len(w)):
        k=tuple(w[i-n:i]); c+=k in seen; seen.add(k)
    return c/max(1,len(w)-n)
for f in sorted(glob.glob('/srv/dev-bulk/datasets/draft-texts/rec/*.drec')):
    b=open(f,'rb').read(); r,w=struct.unpack('<2I',b[8:16]); ids=np.frombuffer(b,'<i4',r+w,40); W=ids[r:].tolist(); H=W[:w//2]
    print(f"{os.path.basename(f)[:-5]:10s} read {r} wrote {w}: distinct {len(set(W))/w:.2f}, repeats of 8 words {loop(W):.2f}, first half {loop(H):.2f}", repr(tok.decode(W[-60:]))[:200] if tok else W[-30:])
