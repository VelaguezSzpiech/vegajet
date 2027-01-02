from pathlib import Path
import json
base="stock"
arms={"stock":(2048,0,2),"long":(2048,2,2),"slab":(2048,770,2),"copy":(2048,802,2),"adapt":(2048,834,3),"both":(2048,866,3)}
plan=[]
def line(*a):plan.append(' '.join(map(str,a)))
def variant(role,spec):
    b,f,m=arms[spec]
    line("variant",role,spec,b,f)
    return m
line('pairs',1)
line('suite','public')
for stop in (8192,249984,1047552):
    line('load',stop)
    c=2 if stop==1047552 else 4
    line("layers",15)
    if stop!=249984:
        for i,k in enumerate(('prose','code','edit')):
            variant("raw",base)
            line("decode",k,1,0,256,0)
            order=list(arms)
            a=(i*2+(stop>8192))%len(order)
            order=order[a:]+order[:a]
            for role,names in [('noise0',[base]),('trial',order),('confirm',order[::-1]),('noise1',[base])]:
                for spec in names:
                    m=variant(role,spec)
                    line('decode',k,1,m,256,0)
    for m in (1,2,3,4,5,6,8,12,16,20,24):
        for spec in (('stock','long','slab') if m%3 else ('slab','long','stock')):
            variant("fixed",spec)
            line("verify","fixed",1,m,24,0)
            if spec=='slab':line("tags","fixed",1,m,4,0)
    if stop==249984:
        variant('teacher','slab')
        line('teacher','ib2slab',4,2,160,0)
    if stop>8192:
        for mask in (0,1,2,4,8,3,6,9,12,5,10,7,11,13,14,15):
            line("layers",mask)
            line("variant","mask",f"wide{mask}",16384,770)
            line("recall",f"facts{stop}",c,0,256,0)
            if stop==249984:line("screen",f"stage{mask}",4,2,160,0)
        line("layers",15)
        line('variant','mask','wide15',16384,770)
        for m in (1,2,4,8,12,16,24):line("verify","fixed",1,m,16,0)
    for width in ((2,4) if stop==8192 else ((1,4) if stop==249984 else (2,))):
        for k in ('prose','code','edit'):
            variant('compare','slab')
            line('decode',k,width,0,256,0)
            for spec in ('slab','both'):
                m=variant('compare',spec)
                line('decode',k,width,m,256,0)
name="idx2"
Path("bench/idx2.plan").write_text('\n'.join(plan)+'\n')
Path("wave-b2/wave.json").write_text(json.dumps(dict(name=name,bank="bench-p",plan="idx2.plan",base=base,
     specs=list(arms)[1:],width=1,contexts=[8192,1047552],arms=arms),indent=2))
print(len(plan),'plan operations')
