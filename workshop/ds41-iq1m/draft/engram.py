"""Engram rows on request: reads [k, 4 ids] from the request pipe, answers layers 1 and 14 for the last token."""
import struct,sys,os
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/main/src/tools'); sys.dont_write_bytecode=True
import torch
from ram_t1_weights import hashes,features
T='/srv/dev/projects/ds41-iq1m/main/src/tests/data/engram_hash_tables.bin'; R='$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214'
if sys.argv[1]=='test':
    s=[0,100,2000,31,77,900,5,12]; full=hashes(s,T)
    for p in range(len(s)): assert torch.equal(hashes(s[max(0,p-3):p+1],T)[-1],full[p]),p
    print('window of 4 equals full history'); sys.exit()
q=open(sys.argv[1],'rb'); a=open(sys.argv[2],'wb'); n=0
while (m:=q.read(20)) and len(m)==20:
    k,*t=struct.unpack('<5i',m); i=hashes(t[:k],T)[-1:]
    a.write(torch.cat([features(R,i,l) for l in (1,14)]).numpy().tobytes()); a.flush(); n+=1
print('rows served',n)
