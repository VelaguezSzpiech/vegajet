import struct,sys
b=open('/srv/dev/projects/hy41-flash/tools-hy/header-xylo.bin','rb').read();o=8
def u(f):
    global o
    v=struct.unpack_from('<'+f,b,o)[0];o+=struct.calcsize('<'+f);return v
def s():
    global o
    n=u('Q');v=b[o:o+n];o+=n;return v.decode('utf8','replace')
F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t==8:return s()
    if t==9:
        et=u('I');n=u('Q');return [val(et) for _ in range(n)]
    return u(F[t])
nt=u('Q');nk=u('Q')
for _ in range(nk): s();val(u('I'))
L=[]
for _ in range(nt):
    n=s();nd=u('I');d=[u('Q') for _ in range(nd)];t=u('I');L.append((u('Q'),n,d,t))
L.sort();R={}
for a,c in zip(L,L[1:]):
    e=1
    for x in a[2]: e*=x
    if '_exps' in a[1] or a[3]==8: R.setdefault(a[3],set()).add(round((c[0]-a[0])/e*256,4))
print(R)
