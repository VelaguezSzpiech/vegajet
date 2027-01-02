#!/usr/bin/env python3
"""simsum.py: forecast of the whole draft step: measured launches of best6+tail3 (cards/whole13.log, card 0) times simulated new/base per kind of work."""
import json,glob,re,sys
from collections import defaultdict
KIND=[('product',r'mm\d'),('output matrix',r'shlds2'),('head',r'head'),('conf',r'conf'),('norm',r'norm'),('attention',r'_(q|score|scoreH|softmax|sum4|sum4H|value)(_r\d)?$'),('exchange',r'_ar'),('pick',r'pick'),('rest',r'.')]
kind=lambda n: next(k for k,p in KIND if re.search(p,n))
def sim(dirs):
    us=defaultdict(float); cnt={}
    for j in glob.glob('sim20/norms_s/*.json'):
        for k,v in json.load(open(j))['kernels'].items(): us[k]=v['us']
    for d in dirs:
        for j in sorted(glob.glob(f'sim20/{d}/*.json')):
            data=json.load(open(j))
            if data['rc'] or data['stopped']: sys.exit(j+' failed')
            for k,v in data['kernels'].items(): us[k]=v['us']
            for l in open(j[:-4]+'log'):
                m=re.match(r'COUNT (\S+?)(c\d+s\d+)? (\d+)$',l)
                if m: cnt.setdefault(d,{})[m[1]+(m[2] or '')]=int(m[3])
    out=defaultdict(float); miss=[]
    for k,n in cnt[dirs[0]].items():
        b=re.sub(r'c\d+s\d+$','',k)
        if b in us: out[kind(b.split('@')[0])]+=n*us[b]
        else: miss.append(k)
    return out,miss
def meas(case):
    o=defaultdict(float)
    for l in open('cards/whole13.log'):
        if l.startswith('COST') and 'arm=best6+tail3 case=%d'%case in l and 'card=0' in l:
            o[kind(re.search(r'name=(\S+)',l)[1])]+=float(re.search(r' us=(\S+)',l)[1])
    return o
for case,base,new,total in ((0,['base_s'],['new_s'],3283),(1,['base_l'],['new_l'],3966)):
    m=meas(case); b,mb=sim([base[0]] if case==0 else ['base_l','base_s']); n,mn=sim([new[0]] if case==0 else ['new_l','new_s'])
    print(f'case {case}: missing base {mb} new {mn}'); f=0
    for k in [x for x,_ in KIND]:
        if k=='exchange': r=(16+ (m[k]-16)*(3/7*0.8+0.0) if False else None); v=m[k]*0.62; why='rule: 3/7 of the bytes, 20 % fewer in lines, half of it latency'
        elif k=='pick': v=m[k]-45*0.6; why='estimate'
        else: v=m[k]*(n[k]/b[k]) if b[k] else m[k]; why=f'sim {b[k]:.0f} -> {n[k]:.0f}'
        f+=m[k]-v; print(f'  {k:14s} measured {m[k]:7.1f} -> {v:7.1f}  {why}')
    print(f'  step {total} -> {total-f:.0f} ESTIMATE, saved {f:.0f}')
