"""Time of a traced prompt per host phase and card, with floors: python3 table_block.py FILE.tsv"""
import sys,struct
from collections import Counter,defaultdict
P=defaultdict(list);C={};M=defaultdict(list);mac=[Counter() for _ in range(3)];ms=[Counter() for _ in range(3)]
for l in open(sys.argv[1]):
    t,s,r,*a=l.rstrip('\n').split('\t')
    if t=='P' and a[1]!='BARRIER':
        n=a[1].replace('vj_ds41_tile_','').removesuffix('@vram');P[int(s),int(r)].append((int(a[7]),int(a[8]),n,int(a[2])*int(a[3])))
        if n.startswith(('q5k_','q8_','bf16_')) and a[14]!='-':
            b=bytes.fromhex(a[14]);w,x,y,nr,nc=struct.unpack_from('<QQQII',b);mac[int(r)][n]+=nr*nc*int(a[3])*16*int(a[9]);ms[int(r)][n]+=(int(a[8])-int(a[7]))/25e3
    elif t=='C':C[int(s),int(r)]=tuple(map(int,a))
    elif t=='M':M[int(s)].append((a[1],int(a[2])) if len(a)>2 else (a[0],int(a[1])))
for r in range(3): print('card',r,'dense %.3f T products in %.0f ms = %.2f T/s, at 6.62 T/s %.0f ms |'%(sum(mac[r].values())/1e12,sum(ms[r].values()),sum(mac[r].values())/sum(ms[r].values())/1e9,sum(mac[r].values())/6.62e9),' '.join('%s %.2f T %.2f T/s'%(n,v/1e12,v/ms[r][n]/1e9) for n,v in mac[r].most_common(7)))
