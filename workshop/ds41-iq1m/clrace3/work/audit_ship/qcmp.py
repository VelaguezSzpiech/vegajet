import re,glob,collections
UP=collections.Counter()
def norm(f):
    ids={};o=[]
    for l in open(f):
        c=l.rstrip('\n').split('\t')
        if c[0]=='host': continue
        if c[1]=='upload' and re.fullmatch(r'm:[0-9a-f]+-[0-9a-f]+',c[6]) and int(c[6][2:].split('-')[1],16)-int(c[6][2:].split('-')[0],16)==64: UP[f]+=1; continue
        if c[1]=='done': continue
        for i in (3,4): c[i]=re.sub(r'd(\d)n\d+',r'd\1',c[i]); c[i]=re.sub(r'f([0-9a-f]{6,})#',lambda m:'f%d#'%ids.setdefault(m[1],len(ids)),re.sub(r'\bh\d+','h',c[i]))
        for i in (5,6):
            if c[i]!='-': c[i]=','.join('%d+%d'%(ids.setdefault(a,len(ids)),int(b,16)-int(a,16)) for a,b in (x[2:].split('-') for x in c[i].split(',')))
        o.append(c)
    return o
R=collections.Counter()
for f in sorted(glob.glob('d/*.T*.tsv')):
    a,b=norm(f),norm(f.replace('.T','.U')); k='same' if a==b else 'DIFF'; R[k]+=1
    if k=='DIFF': d=[(x,y) for x,y in zip(a,b) if x!=y]; print(f,len(a),len(b),len(d),d[0])
print(R)

print('64-byte uploads per step, staging / ship by switch set:'); T=collections.defaultdict(set)
for f in glob.glob('d/*.T*.tsv'): T[re.search(r'\.T(\w+)',f)[1]].add((UP[f],UP[f.replace('.T','.U')]))
print(dict(T))
