# read_test.py : the reading rules on made-up logs: forecast values pass; one wrong bit, a missing kernel, a missing place or half the saving break them
import read as r, forecast as f
def log(scale=1.,bit=None,drop=None,skip=None,order=None):
    o=[]
    for p in (1200,f.MID,f.BIG):
        if p==skip: continue
        far=p>=f.MID; F=f.forecast(p) if far else ({m:20. for m in f.M},{m:1. for m in f.M},0,0)
        for m in f.M:
            k=['dense_q5k_p8_m']+(['csa_rows_p4']if 2<=m<=5 or(m==6 and far) else [])+(['idx_scan_list'] if far else [])
            o.append(f'ARM LAUNCHES m={m} pos={p} arm=1 checked=1 first>this: '+' '.join(f'vj_ds41_iq1m_{x}:0>4' for x in k if not(drop and drop in x and far)))
            for a in (0,1): o+= [f'MEASURED ARM m={m} pos={p} arm={a} opt=0x0 reps=6 min=1 p25=1 median={F[0][m]-a*scale*F[1][m]:.3f} ms',f'VERDICT arm={a} against arm=0 m={m} pos={p}: '+('FAIL' if (m,p,a)==bit else 'PASS')]
    return '\n'.join(o)
ok=lambda **k: not r.read(log(**k))[0]
assert ok(),r.read(log())[0]; assert not ok(bit=(3,f.MID,1)); assert not ok(drop='idx_scan'); assert not ok(drop='csa_rows'); assert not ok(skip=f.BIG); assert not ok(scale=.5); assert not r.read('')[0]==[]
print('PASS reading rules: right log accepted, six wrong logs refused')
