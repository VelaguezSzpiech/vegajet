import hashlib,os,sys
D=sys.argv[1]; first=open('mod/SHA256SUMS').readline(); sep=first[64:64+1]
want={n for n in os.listdir(D) if n.endswith('.hsaco')}
with open(D+'/SHA256SUMS','w') as f:
    for n in sorted(want):
        b=open(D+'/'+n,'rb').read(); f.write(f'{hashlib.sha256(b).hexdigest()} {len(b)} {n}\n')
