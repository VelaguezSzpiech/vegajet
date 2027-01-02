import re,sys,collections
R=collections.defaultdict(dict)
for x in open(sys.argv[1],errors='replace'):
    a=re.match(r'FLOWL (\d+) r(\d+) n6 p16 (.*)',x)
    if a: R[int(a[1])][int(a[2])]=[int(i.split(':')[0]) for i in a[3].split()]
for l in range(30,40):
    c=collections.Counter(e for r in R[l].values() for e in r)
    print(l,'unique',len(c),'max rows per expert',max(c.values()),'hist',sorted(collections.Counter(c.values()).items()),[e for e,k in c.items() if k==max(c.values())])
print('all layers max:',{l:max(collections.Counter(e for r in R[l].values() for e in r).values()) for l in R})
print('unique:',{l:len({e for r in R[l].values() for e in r}) for l in R})
