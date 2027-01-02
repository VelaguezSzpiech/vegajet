"""Account for the actual scheduled jobs (including padded rows) on the tl15 ABI."""
from collections import Counter, defaultdict
import re,sys
from tile_times import require


def budget(path):
    layer={}; jobs=Counter(); slots=Counter(); mac=Counter(); ms=Counter()
    for line in open(path):
        a=line.split(); step=int(a[1]); rank=int(a[2])
        if a[0]=='D':
            require(step not in layer,'repeated layer')
            layer[step]=tuple(map(int,(a[2],*a[-2:])))
        if a[0]!='P': continue
        m=re.fullmatch('vj_ds41_tile_(gu|dn)_(.+)_k(1|2|4|8|16)',a[4])
        if not m: continue
        op,fmt,k=m.groups(); k=int(k); gx,gy,bx=map(int,a[5:8]); t0,t1=map(int,a[-2:]); n=gy*k
        require(bx==256 and gx%bx==0 and gy>0 and t1>t0>0,'bad job grid or clock')
        require(gx==5120 if op=='dn' else gx in (512,768,1024),'unexpected shard')
        key=step,rank,op,fmt=='q5k'; jobs[key]+=gy;slots[key]+=n
        shape=rank,op,fmt,k
        ms[shape]+=(t1-t0)/25000
        if op=='gu' and k==16:
            # At max_grid=768 on ALL ranks, the 2304-wide experts must
            # have 768 rows each. Tails may mix shard widths; exclude them.
            require(gx==768,'mixed K16 widths require per-job lengths')
            mac[shape]+=gx*n*5120
    pos=0
    for s,(n,_,_) in sorted(layer.items()):
        require(s//40==pos and n==layer[pos*40][0] and n>0,'missing or inconsistent tile')
        if s%40==39: pos+=n
    require(pos and len(layer)==40*len({s//40 for s in layer}),'missing layer')
    for s,(n,npad,njobs) in layer.items():
        for r in range(3):
            for shared in (False,True):
                for op,f in [('gu',2),('dn',1)]:
                    key=s,r,op,shared
                    require(jobs[key]==f*((n+15)//16 if shared else njobs),'job coverage')
                    require(slots[key]==f*((n+15)//16*16 if shared else npad),'slot coverage')
    require(len(slots)==len(layer)*12,'extra ranks')
    for shape,cost in ms.most_common():
        r,op,fmt,k=shape
        if op!='gu' or r!=0 or k!=16: continue
        floor=mac[shape]*1.07/(60*1725*64*1000)
        print(fmt,k,'ms %.3f issue_floor %.3f TMAC/s %.2f gap %.3f'%(cost,floor,mac[shape]/cost/1e9,cost-floor))

if __name__=='__main__': budget(sys.argv[1])
