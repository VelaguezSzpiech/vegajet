"""Separate unaccounted host time and the cost of catching up the slowest chat.
Reads actual no-restart output; does not infer a per-chat margin histogram.
"""
from pathlib import Path
import re,sys
f=Path(sys.argv[1]);plain={};case='';trace=False
for line in f.open():
    if line.startswith('SWITCH VJ_Q4_'):case=line.rstrip().split(' ',1)[1]
    if line.startswith('ROUND '):
        trace='profiled' in line
        n,k,r,*ph=map(float,re.findall(r'[.\d]+',line));assert len(ph)==4
    if not line.startswith('RESULT '):continue
    m=re.match(r'RESULT chats=(\d+) K=(\d+).*?no pauses: ([.\d]+) per chat, ([.\d]+) slowest, .*?step median ([.\d]+).*?rows ([.\d]+).*?drafts held (\d+)/(\d+)',line)
    n,k,a,b,t,rows,h,d=map(float,m.groups());assert 'restarts 0' in line
    if not k:plain[n]=a;continue
    if trace:continue
    per=1+h/r/n;step=1000*per/a;lag=step*(plain[n]-b)/1000
    print('DERIVED %d %-27s net %.3f ms outside phases %.3f ms (%.1f us/row) tok/step avg %.3f min %.3f; min needs %+.3f tokens at same time; equal-output step cap %.3f ms'%(n,case,step,step-sum(ph),(step-sum(ph))*1000/rows,per,step*b/1000,lag,1000*per/plain[n]))
