from pathlib import Path
import json
base="copy"
# low flags, scheduling flags. 12-token suffixes enabled for every scored arm.
arms={"copy":(0,866),"strip":(163,866),"learn":(163,1890),"gate":(163,3938),
      "exact64":(179,3938)}
depth={1:7,2:3,4:2}
plan=[]
def line(*a):plan.append(' '.join(map(str,a)))
def variant(role,spec):
    low,f=arms[spec]
    line('low',low)
    line("variant",role,spec,16384,f)
def decode(c,k):
    line('low',0)
    line('variant','raw','copy',16384,770)
    line("decode",k,c,0,256,0)
    if k=='code':
        line("drafttime",k,c,3,256,0)
    order=list(arms)
    a=(('prose','code','edit').index(k)*2+c+(stop>8192))%len(order)
    order=order[a:]+order[:a]
    lists=[('trial',order),('confirm',order[::-1])]
    if c==1:lists=[('noise0',[base])]+lists+[('noise1',[base])]
    for role,names in lists:
        for spec in names:
            variant((role if c==1 else ('pair'+role)),spec)
            line('decode',k,c,3 if spec in ('copy','strip') else depth[c],256,0)
def recall(c):
    for spec,m in [('copy',0),('gate',depth[c])]:
        variant('facts',spec)
        line('recall',f'facts{stop}',c,m,256,0)
line('pairs',1)
line('suite','public')
for stop in (249984,8192,1047552):
    line('load',stop)
    line('layers',15)
    if stop==249984:
        variant('quality','copy')
        line('reference','exact-j2',4,1,160,1)
        line('reference','frozen-j2',4,1,160,0)
        line('teacher','batch-j2',4,2,160,0)
        variant('quality','strip')
        line('teacher','exact-batch-j2',4,2,160,1)
        for t in (1,2,3,4):line('teacher',f'joint-j2w{t}',4,t,160,0)
        recall(4)
    for m in (1,4,8,12,2,3,5,6,7,9,10,11,16,20,24):
        for spec in (('copy','strip') if m%3 else ('strip','copy')):
            variant("fixed",spec)
            line("verify","fixed",1,m,24,0)
            if m in (1,4,8,12):
                line("tags","fixed",1,m,12,0)
    if stop==249984:continue
    for c in (2,4):
        for m in ((2,4,6,8,10,12,16) if c==2 else (4,8,12,16,20,24)):
            if c==4 and stop>8192:continue
            variant("curve","strip")
            line('verify','fixed',c,m,20,0)
    if stop==1047552:
        recall(2)
        variant('oracle','copy')
        line('recall',f'facts{stop}',2,0,256,1)
    for c in (1,2,4):
        if stop==1047552 and c==4:
            line('shared')
            recall(4)
        for k in ('prose','code','edit'):decode(c,k)
name="joint2"
Path("bench/joint2.plan").write_text('\n'.join(plan)+'\n')
Path("wave-j2/wave.json").write_text(json.dumps(dict(name=name,bank="bench-j2",plan="joint2.plan",base=base,
     specs=list(arms)[1:],width=1,contexts=[8192,1047552],arms=arms),indent=2))
print(len(plan),'plan operations')
