# LDS address proof for emitted b128 and b32 operations. Count distinct
# words per bank per phase, allowing same-address broadcasts.
checks=0
def check(words):
    global checks
    assert len(set(words))==len({w%32 for w in words})
    checks+=1
for cap,span,prod in [(4,32,48),(6,32,64),(12,8,32)]:
    count=cap*span
    seen=[]
    for wave in range(3):
        ids=[wave*prod+i for i in range(prod) if wave*prod+i<count]
        seen+=ids
        for i in range(0,len(ids),8):
            check([4*x+j for x in ids[i:i+8] for j in range(4)])
        for i in range(0,len(ids),32): check(ids[i:i+32])
    assert seen==list(range(count))
    for base in range(0,count,8):
        # Even the entire wave reads only 32 unique aligned dwords in a
        # b128 instruction, or eight in b32. Any phase is a subset.
        check([4*(base+t%8)+j for t in range(64) for j in range(4)])
        check([base+i%8 for i in range(64)])
print('PASS: %d modeled bank phases, no distinct-word collisions'%checks)
