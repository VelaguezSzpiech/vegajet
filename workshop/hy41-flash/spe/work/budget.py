# Session E, per-rank serialized useful issue model, microseconds/input row
for n,rate in [(8000,440),(980144,230)]:
    duty=1 if n==8000 else .60
    far=max(0,1-2048/n)
    screen=11*n/12*16*128/26.496e6
    relay=(82+11*far)*2*((128*3072*2+59)//60)*64/(128*6850)
    print(n,'screen endpoint',screen,'relay',relay)
    for bits,div in [(32,1),(16,2),(8,4)]:
        # charge no sparse attend before the far boundary (optimistic)
        body=(228+274.1+115.6+55.5+40.7*far)/div+screen/2
        print(bits,'issue',body,'serial',body+relay,'ceil',1e6*duty/(body+relay),'no link',1e6*duty/body,'cut need',1-1e5*duty/rate/(body+relay))
    print('budget',1e5/rate,'paced active',1e5/rate*duty)
for rate,active in [(440,2176),(230,2600)]:
    for s in [60,120,180,400,1411]:
        print(rate,s,1e6/(1e6/rate-s),rate*active/(active-s))
