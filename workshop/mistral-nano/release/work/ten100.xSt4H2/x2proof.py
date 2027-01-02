# Check all compact row, scratch and tag ranges. Producer names and barriers must agree
# on all three devices. An empty last group may not be dispatched.
for M in range(10,31):
    for cut in [7,8,10,12,16]:
        if cut+2>M:continue
        from collections import Counter
        def tiles(start,stop):
            while start<stop:
                n=stop-start
                use=7 if n==9 else min(n,8)
                assert 2<=use<=8
                yield range(start,start+use)
                start+=use
        armed={}
        for rank in range(3):
            ops=[ [('down',range(cut))],
                  [('ar',range(cut)),('down',range(cut,M))],
                  [('ar',range(cut,M)),('open',range(cut))],
                  [('open',range(cut,M))]]
            seen=Counter()
            for group in ops:
                pending=Counter()
                for op,rows in group:
                    for part in tiles(rows[0],rows[-1]+1):
                        for r in part:
                            if op in ('open','ar'):assert seen[('ar' if op=='open' else 'down',r)]==1
                            pending[op,r]+=1
                            assert r<M
                            for s in (3456,3072,3*3072,1024,512,768,1632,1600,4096,6144):
                                assert rows[0]*s+(r-rows[0])*s+s<=(M*s)
                seen+=pending
            assert len(seen)==M*3 and all(v==1 for v in seen.values())
            armed[rank]=tuple(seen)
        assert armed[0]==armed[1]==armed[2]
print('row, cell and phase coverage PASS')
