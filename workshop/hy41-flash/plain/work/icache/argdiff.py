import struct,collections
from ic import *
def L(f):
    mem=[];r=collections.defaultdict(list)
    for s in open(f):
        p=s.split()
        if p[1]!='0':continue
        if p[0]=='MEM': mem.append((int(p[2]),int(p[3])))
        elif p[0]=='LAUNCH': r[int(p[2])].append(p)
    return sorted(mem),r
D={n:L(n+'.dump') for n in('base','mid','new')}
def nm(mem,v):
    for i,(a,n) in enumerate(mem):
        if a<=v<a+n: return f'buffer of {n} B at {a:x} +{v-a}'
for x,y in(('base','mid'),('mid','new')):
    print('==',x,'->',y); 
    for l in(3,5):
        for p,q in zip(D[x][1][l],D[y][1][l]):
            if p[3]!=q[3]: print('  layer',l,'kernel',p[3],'->',q[3]); continue
            a,b=bytes.fromhex(p[8]),bytes.fromhex(q[8])
            for i in range(0,len(a)//8*8,8):
                u,v=struct.unpack_from('<Q',a,i)[0],struct.unpack_from('<Q',b,i)[0]
                if u!=v: print('  layer',l,p[4],p[3][8:],'byte',i,nm(D[x][0],u) or hex(u),'->',nm(D[y][0],v) or hex(v))
A={}
for n,lst in(('base','pack-base137-down64'),('mid','pack-base137-downsl-gate1-core2-trips2'),('new','pack-base137-downsl-gate1-core2-trips2-engram2')): A[n]=layout(pack(E+'eng15/'+lst+'.txt'))[0]
print('placement in the image, offset (4 KB pages touched)')
for k in('vj_hy41_q8s_one_l16','vj_hy41_q8s_one_l8','vj_hy41_lin_in4_t','vj_hy41_lin_qk_t','vj_hy41_q8s_val_t','vj_hy41_site4_send64_mix','vj_hy41_q8_row1_nb8_t','vj_hy41_split_last_t','vj_hy41_core2_win','vj_hy41_core2_spr'):
    print('  %-28s'%k[8:],' | '.join('%s %6d (%d)'%(n,A[n][k],(A[n][k]+SZ[k]-1)//4096-A[n][k]//4096+1) if k in A[n] else n+' -' for n in A))
