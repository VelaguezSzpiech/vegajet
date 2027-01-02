import json,os
for f in ['v1a','v1b','v2a','v2b','v2sys','v3a','v3b','v3sys']:
    if not os.path.exists(f'ab3_{f}.log'): continue
    o=[]
    for l in open(f'ab3_{f}.log'):
        if 'VJ_M5N' in l: j=json.loads(l[l.index('{'):]);o.append((round(j['decode_ms']/199,3),sum(i*x for i,x in enumerate(j['ids']))%99991))
        elif 'engine:' in l or 'Hang' in l: o.append(l.strip())
    print(f,o)
