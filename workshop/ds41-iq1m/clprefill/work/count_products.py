"""Products of a traced prompt, needed and launched, per card: python3 count_products.py FILE.tsv [N_TOKENS]
Needed: 288,000 (token, expert) pairs of 1200 tokens. Launched: grid x K x columns. gu columns 5120, Down columns = the inter part of the card (gu grid / 2)."""
import sys,struct
from collections import defaultdict
N=int(sys.argv[2]) if len(sys.argv)>2 else 1200;PEAK=60*64*1.725e9/1e12
D=[defaultdict(float) for _ in range(3)];rowsK=[defaultdict(int) for _ in range(3)];lay=defaultdict(lambda:defaultdict(int));launch=[defaultdict(float) for _ in range(3)];inter=defaultdict(set);ms=[defaultdict(float) for _ in range(3)]
for l in open(sys.argv[1]):
    t,s,r,*a=l.rstrip('\n').split('\t')
    if t!='P' or a[1]=='BARRIER':continue
    n=a[1].replace('vj_ds41_tile_','').removesuffix('@vram');r=int(r);gx,gy=int(a[2]),int(a[3]);d=(int(a[8])-int(a[7]))/25e3
    if n.startswith(('q5k_','q8_','bf16_')):
        b=bytes.fromhex(a[14]);*_,nr,nc=struct.unpack_from('<QQQII',b);D[r]['dense '+n]+=nr*nc*gy*16*int(a[9]);ms[r]['dense '+n]+=d
    elif n[:3] in('gu_','dn_'):
        K=int(n.rsplit('_k',1)[1]);sh='shared' if 'q5k' in n else 'routed'
        if n[0]=='g':
            D[r][sh+' gu']+=gx*gy*K*5120;inter[sh,int(s),r].add(gx//2);ms[r][sh+' gu']+=d
            if sh=='routed':rowsK[r][K]+=gy*K;lay[int(s)][r]+=gy*K;launch[r][K]+=d
        else:
            i=inter[sh,int(s),r];D[r][sh+' dn']+=5120*gy*K*max(i);ms[r][sh+' dn']+=d
print('inter parts routed',sorted({(r,x) for (h,s,r),v in inter.items() if h=='routed' for x in v}),'shared',sorted({(r,x) for (h,s,r),v in inter.items() if h=='shared' for x in v}))
for r in range(3):
    tot=sum(D[r].values());print('card %d %.3f T products, at %.2f T/s %.0f ms'%(r,tot/1e12,PEAK,tot/PEAK/1e9))
    for k in sorted(D[r]):print('   %-16s %.3f T  floor %.0f ms, measured %.0f ms'%(k,D[r][k]/1e12,D[r][k]/PEAK/1e9,ms[r][k]))
    print('   routed rows by K',dict(rowsK[r]),'sum',sum(rowsK[r].values()),'needed',N*240,'extra %.2f %%'%(100*(sum(rowsK[r].values())/(N*240)-1)),'gu ms by K',{k:round(v) for k,v in launch[r].items()})
print('all cards / 3: %.0f ms'%(sum(sum(d.values()) for d in D)/3/PEAK/1e9),'layer 39 rows',dict(lay[39]))
