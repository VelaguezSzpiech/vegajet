cd /srv/dev-bulk/builds/m5n/wins/work; python3 - <<'P'
import json,os
for f in ['a','b','all','sys','allsys']:
    p=f'ab6_{f}.log'
    if os.path.exists(p):
        o=[]
        for l in open(p):
            if 'VJ_M5N' in l: j=json.loads(l[l.index('{'):]);o.append((round(j['decode_ms']/199,3),sum(i*x for i,x in enumerate(j['ids']))%99991))
            elif 'engine:' in l: o.append(l.strip())
        print(f,o)
P
grep '^path rank 1' prof6.log; python3 ../src/tools/m5n/m5n_oracle.py cmp --ref ../../mtp-prefill/work/ref40 --got got_v6 --min-cos 0.998 | tail -1
