# Read only the first 768 rows of 32 experts from each of Gate and Up.
import struct,sys,re,pathlib
root=pathlib.Path(sys.argv[1]).parent
assert (root/'VERIFIED').exists()
sz=[1,1,2,2,4,4,4,1,None,None,8,8,8]
def unpack(s):return struct.unpack('<'+s,f.read(struct.calcsize('<'+s)))
def text():return f.read(unpack('Q')[0])
def skip(t):
 if t==8:text()
 elif t==9:
  a,n=unpack('IQ')
  if a==8:
   for _ in range(n):text()
  else:f.seek(sz[a]*n,1)
 else:f.seek(sz[t],1)
for p in sorted(root.glob('*-of-00005.gguf')):
 with p.open('rb') as f:
  magic,v,nt,nk=unpack('4sIQQ');assert magic==b'GGUF';align=32
  for _ in range(nk):
   name=text();t,=unpack('I')
   if name==b'general.alignment':align,=unpack('I')
   else:skip(t)
  found={}
  for _ in range(nt):
   name=text();n,=unpack('I');dims=unpack('Q'*n);ty,off=unpack('IQ')
   m=re.fullmatch(rb'blk\.(\d+)\.ffn_(gate|up)_exps\.weight',name)
   if ty==41 and m:
    assert dims==(5120,2304,384);found.setdefault(m[1],{})[m[2]]=off
  start=(f.tell()+align-1)//align*align
  for layer,parts in found.items():
   if len(parts)!=2: continue
   with open('block4/gu.bin','wb') as out:
    for i in range(32):
     for part in (b'gate',b'up'):
      f.seek(start+parts[part]+i*2304*720);buf=f.read(768*720);assert len(buf)==768*720;out.write(buf)
   print('real Q1_0 layer',layer,'64 matrices');sys.exit(0)
raise ValueError('no Q1_0 pair')
