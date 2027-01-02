# Synthetic row inputs through real projections as in the wire proof.
# Optimistic bit count for exact sum formats, excl. headers, packet padding and compaction.
import numpy as np
import sys
x=np.fromfile(sys.argv[1],dtype='<f4').reshape((3,96,2048)).astype('f2').astype('f4')
y=x.sum(axis=0).reshape(-1,4,512).transpose(0,2,1)
bits=y.view('u4'); nz=np.where(bits>0,bits,0x80000000).astype('u4')
used=(32-np.log2(nz&(-nz))).astype('i'); used[y==0]=1
print('fraction equal to fp16:',np.mean(y==y.astype('f2').astype('f4')))
for b in (18,19,20,21,22):
 extra=(used>3+b).mean(); cost=b+1+extra*(29-b)
 print('1 sign,5 exponent,%d fraction; escapes %.1f%%; cost with one bitmap and packed remaining exact bits %.2f'%(b-6,extra*100,cost))
for n in (32,64,128,256):
 z=y.reshape(-1,n//4,4); B=bits.reshape(z.shape); l=used.reshape(z.shape); e=(B>>23)&255;mx=e.max(axis=(1,2),keepdims=True)
 required=(l-8+mx-e).astype('i'); required[z==0]=1
 print('shared exponent',n,'fixed width 18 fits entire block %.1f%%'%(100*(required.max(axis=(1,2))<=18).mean()))
