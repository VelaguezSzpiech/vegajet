"""How often are the words of the new draft already in the draft before it (same places)? Only then can the Engram rows of a drafted step be read while the draft runs."""
import struct,numpy as np
f=open('sim_texts.bin','rb'); n,=struct.unpack('i',f.read(4)); R={}
for _ in range(n):
    nm=f.read(16).split(b'\0')[0].decode(); a,b=struct.unpack('2i',f.read(8)); g=lambda k:np.frombuffer(f.read(4*k),'i4')
    ids,A,d=g(a),g(b),g(5*b).reshape(b,5); g(10*b)
    for lag in(1,2,3):
        for k in(1,2,3):
            if k+lag>5: continue
            m=[(d[i,:k]==d[i-lag,lag:lag+k]).all() and (d[i-lag,:lag]==ids[A[i-lag]+1:A[i-lag]+1+lag]).all() for i in range(lag,b)]
            R.setdefault((nm[0],lag,k),[]).append(np.mean(m))
for k,v in sorted(R.items()): print(k[0],f'draft {k[1]} words old, next {k[2]} words the same: {np.mean(v):.2f}')
