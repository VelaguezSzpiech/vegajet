import struct
d=[0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12]
bases=[-12,-6,-4,-3,-1,0,2,8]
pair=bases+[v+4 for v in bases]
table=[pair.index(v) for v in d]
print('map',table)
assert len(set(table))==15
value=[128+2*x for x in bases]
print('LUT',*(hex(v) for v in struct.unpack('II',bytes(value))))
for k in range(65536):
 x=(k<<16)|(k^0xaed1)
 u=sum(table[(x>>(4*i))&15]<<(4*i) for i in range(8))
 for j in (0,1):
    y=u>>(j*4)
    t=sum(value[(y>>(8*h))&7]<<(8*h) for h in range(4))
    z=(t+(y&0x08080808))^0x80808080
    assert z==sum((d[(x>>(8*h+4*j))&15]*2&255)<<(8*h) for h in range(4))
print('LUT packed byte pairs all passed, dots bounded',32*127*24)
