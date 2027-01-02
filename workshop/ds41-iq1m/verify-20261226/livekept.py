# livekept.py : words kept per step in the recorded live runs of the engine (short context), by kind of text. From the .drec step list.
import struct,glob,os,re,collections
import numpy as np
R=collections.defaultdict(lambda:[0,0,0,0])
for f in sorted(glob.glob('/srv/dev-bulk/datasets/draft-texts/rec/*.drec')):
    b=open(f,'rb').read(); r,w,first,n,co,top=struct.unpack('<6I',b[8:32]); o=40+4*(r+w)
    s=np.frombuffer(b,np.dtype([('pos','<u4'),('keep','<u4'),('sum','<u8')]),co,o)
    s=s[s['pos']>=r]
    k=re.match(r'[a-z]+',os.path.basename(f))[0]; e=R[k]; e[0]+=1; e[1]+=len(s); e[2]+=int(s['keep'].sum()); e[3]+=int((s['keep']==1).sum())
for k,(t,n,kept,one) in sorted(R.items()): print('%-8s texts %2d  steps %5d  words a step %.2f  steps that kept 1 word %.0f%%'%(k,t,n,kept/n,100*one/n))
