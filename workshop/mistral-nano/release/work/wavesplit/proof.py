import random,struct
def f(x):return struct.unpack('f',struct.pack('f',x))[0]
for k in [512,1536,1632,3072,4096]:
 g=32 if k==512 else 64
 for split in (2,4):
  s=g//split
  for m in (8,10,20,30):
   for rows in (1376,3072,4096,87392,3200,6144,6912):
    nw=max((m+3)//4,(239+((rows+63)//64)*split)//(((rows+63)//64)*split))
    assert nw<=8 and nw*64*16*(5 if split==2 else 4)+20480<=65536
   for trial in range(128):
    vals=[f(random.uniform(-5,5)) for _ in range(g)]
    out=[]
    for i in range(split):
     hist={}
     for j in range(s):
      v=vals[i*s+j]; h=0
      while j>>h&1:v=f(v+hist[h]);h+=1
      hist[h]=v
     out.append(v)
    def tree(a):
     while len(a)>1:a=[f(x+y) for x,y in zip(a[::2],a[1::2])]
     return a[0]
    assert tree(out)==tree(vals)
print('split order and LDS bounds passed')
