# launches and sums per card of the Q5_K kernels in fa24, layers 0-19, 20-39
import collections
T=collections.Counter();N=collections.Counter()
for l in open('/srv/dev/projects/ds41-iq1m/clpipe/work/fa24.tsv'):
    x=l.rstrip('\n').split('\t')
    if x[0]=='P' and 'q5k' in x[4]:
        k=(x[4].replace('vj_ds41_tile_',''),x[2],int(x[1])%40>=20);T[k]+=(int(x[11])-int(x[10]))/25e3;N[k]+=1
for k in sorted(T): print(k,N[k],round(T[k],1))
