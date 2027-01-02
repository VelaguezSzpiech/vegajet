import combined_read as c
L=[]
for p in (1200,262032,1047920):
    for m in (1,6):
        L+=[f'VERDICT arm=1 against arm=0 m={m} pos={p}: PASS (bit for bit equal)']
        for a in (0,1):
            L+=[f'MEASURED EXACT m={m} pos={p} logits relL2=5e-7 window rows=40 arm={a} PASS',f'MEASURED ARM m={m} pos={p} arm={a} opt=0x1 reps=5 min=1.0 p25=1.0 median={20-a}.5 p75=1 ms',
                f'MEASURED WALK m={m} pos={p} steps=96 mean={15-a}.000 mean_after_quarter=1 median=1 min=1 max=1 ms per step | prep=0 us | experts from RAM 0.27 per step, shards 1 | arm={a} of 2 opt=0x1 block=16 mean_without_first_of_block=1 words/s all kept=66.0']
for m in (1,6): L+=[f'LONG_CHAIN ran layers=8 rows={m} pos=262128 switch=longchain',f'INDEX_SPLIT ran layers=20 rows={m} pos=1 switch=idxsplit20',f'INDEX_SPLIT ran layers=2,8,14 rows={m} pos=1 switch=idxsplitlow']
L+=['launches wave_score_mx4_m6:0>8']; good='\n'.join(L); b,o=c.read(good); assert not b,b; assert len([x for x in o if x.startswith('walk')])==6,o
n=0
for i,l in enumerate(L):
    if l.startswith(('MEASURED ARM','MEASURED WALK')): continue
    assert c.read('\n'.join(L[:i]+L[i+1:]))[0],l; n+=1
    if 'PASS' in l: assert c.read('\n'.join(L[:i]+[l.replace('PASS','FAIL')]+L[i+1:]))[0],l; n+=1
assert not c.read(good.replace('262032','262128'))[0] and c.read(good.replace('262032','261900'))[0] # the place wished for, and one too far below
assert c.read(good+'\nflow LONG_CHAIN stopped at layer 2')[0]; print('PASS combined_read: good log accepted,',n+1,'damaged logs refused')
