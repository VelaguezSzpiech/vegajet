import sys; sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/clmri/work/real')
exec(open('/srv/dev/projects/ds41-iq1m/clmri/work/real/t2.py').read().split('for m in (1,6):')[0])
print('lent KV-tail slots (short context): 36 + ~200')
for m in (1,6):
    for name,hot in (('S315',S315),('refit',new)):
        for slots in (36,236):
            print(m,name,slots,fmt(mean(hot,slots,m)))
