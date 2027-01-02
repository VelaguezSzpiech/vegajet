import os,sys,hashlib
for D in sys.argv[1:]:
    with open(D+'/SHA256SUMS','w') as f:
        for n in sorted(os.listdir(D)):
            if n.endswith('.hsaco'): b=open(D+'/'+n,'rb').read();f.write(f'{hashlib.sha256(b).hexdigest()} {len(b)} {n}\n')
