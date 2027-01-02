"""Offline controls for device-only remaps; no HIP runtime."""
from random import Random
import struct
rng=Random(906)
# Decode actual gfx9 DS bit-mask mode and quad DPP constants, independently of XOR oracle.
def src(l,imm):
    if imm<256: return l//4*4+((imm>>(2*(l%4)))&3)
    return (l&32)+(((l&(imm&31))|((imm>>5)&31))^((imm>>10)&31))
for m,i in [(1,0xb1),(2,0x4e),(4,0x101f),(8,0x201f)]:
    assert all(src(l,i)==l^m for l in range(64))
assert any(src(l,0xb0)!=l^1 for l in range(64))
print('PASS: 256 lane partner comparisons and bad selector rejected')
# Quant: old 16 active lanes x4 vs new 32 x2. Include token strides and 2-lane W4 packs.
def owners(m,cols,width,step):
    return sorted((t, t*cols*4+128*b+16*(l%8), t*(cols//32)+b, l%8) for t in range(m) for g in range(cols//256) for l in range(width) for i in range(0,8,step) for b in [g*8+l//8+i])
for m in [2,3,4,5,6]:
    for c in [256,1280,5120]:
        base=owners(m,c,16,2)
        assert base==owners(m,c,32,4) and base!=owners(m,c,32,5)
print('PASS: 15 quant launch maps and bad step rejected')
# Compare old scalar metadata + two half dots versus vector metadata + full dot on strided records.
for m in [4,6]:
    rec=bytearray()
    for t in range(m):
        for b in range(128):
            x=[rng.randrange(-127,128) for _ in range(32)]
            rec+=struct.pack('<32bfi8x',*x,rng.random(),8*sum(x))
    neg=0
    for p in range(0,len(rec),48):
        q=struct.unpack_from('<32b',rec,p); w=rng.randbytes(16)
        a=struct.unpack_from('<f',rec,p+32)[0]; s=struct.unpack_from('<i',rec,p+36)[0]
        vec=struct.unpack_from('<fi',rec,p+32)
        ref=0
        for i in range(32):
            n=w[i//2]>>(4*(i%2))&15
            ref+=(n if n<8 else n-16)*q[8*(i//8)+4*(i%2)+(i//2)%4]
        val=0
        for j in range(4):
            word=int.from_bytes(w[4*j:4*j+4],'little')^0x88888888
            for k in range(8): val+=((word>>(8*(k%4)+4*(k//4)))&15)*q[8*j+k]
        assert (a,s)==vec and val-vec[1]==ref
        neg+=val-(vec[1]^1)!=ref
    assert neg==m*128
    print(f'PASS: M={m} {neg} WoA exact integer dots/metadata and {neg} corrupted sums rejected')
