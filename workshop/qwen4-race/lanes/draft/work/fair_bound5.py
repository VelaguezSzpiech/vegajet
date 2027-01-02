"""DERIVED upper bound for a one-row reallocation to a persistent slowest chat.
Hold check time and number of checks fixed. Ignore cooldowns and new slowest chats.
Account for losing one high-probability proposal whenever a bid is displaced.
"""
from pathlib import Path
import re
plain={};case='';rounds=0
for line in (Path(__file__).parent/'long3.log').open():
    if line.startswith('SWITCH '):case=line.split()[1]
    if line.startswith('ROUND '):rounds=int(re.search(r'rounds=(\d+)',line)[1]);continue
    if not line.startswith('RESULT '):continue
    m=re.match(r'RESULT chats=(\d+) K=(\d+).*?no pauses: ([.\d]+) per chat, ([.\d]+) slowest, .*?rows ([.\d]+).*?drafts held (\d+)/(\d+)',line)
    n,k,a,b,r,h,d=map(float,m.groups())
    if k==0:plain[n]=a;continue
    if case!='VJ_Q4_MTP_TAILS=1':continue
    u=1+h/(rounds*n);step=u/a;need=(plain[n]-b)*step
    print('DERIVED',int(n),'tok/round to catch plain %.3f, aggregate surplus %.3f'%(need,n*(a-plain[n])*step))
    for chance in (.50,.60,.70,.80):
        swaps=need/chance;loss=swaps*(h/d-chance);pred=a-loss/(n*step)
        print('  chance %.2f transfer %.3f rows per round, avg %.3f -> %.3f/s'%(chance,swaps,a,pred))
