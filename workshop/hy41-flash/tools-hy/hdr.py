import struct,sys,collections,re
b=open(sys.argv[1],'rb').read();o=8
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
nt=u('Q');nk=u('Q');print('tensors',nt,'kv',nk)
for _ in range(nk):
    k=s();v=val(u('I'))
    if not k.startswith('tokenizer') and 'engram' not in k: print(k,'=',str(v)[:140])
T={0:('F32',1,4),1:('F16',1,2),30:('BF16',1,2),8:('Q8_0',32,34),12:('Q4_K',256,144),11:('Q3_K',256,110),14:('Q6_K',256,210),13:('Q5_K',256,176),2:('Q4_0',32,18),16:('IQ2_XXS',256,66),17:('IQ2_XS',256,82),18:('IQ3_XXS',256,98),20:('IQ4_NL',32,18),21:('IQ3_S',256,110),22:('IQ2_S',256,82),23:('IQ4_XS',256,136),28:('IQ2_S',256,82),10:('Q2_K',256,84),26:('I32',1,4)}
g=collections.OrderedDict()
for _ in range(nt):
    n=s();nd=u('I');d=[u('Q') for _ in range(nd)];t=u('I');u('Q')
    e=1
    for x in d:e*=x
    nm,bl,by=T.get(t,('T%d'%t,1,0));z=e//bl*by
    k=(re.sub(r'\bblk\.\d+\.','blk.N.',n),tuple(d),nm);c=g.setdefault(k,[0,0]);c[0]+=1;c[1]+=z
tot=0
for k,(c,z) in g.items(): tot+=z;print('%-44s %-22s %-8s x%-3d %9.3f GiB'%(k[0],k[1],k[2],c,z/2**30))
print('total',tot/2**30)
