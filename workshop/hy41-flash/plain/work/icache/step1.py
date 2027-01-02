from ic import *
P='/srv/dev-bulk/builds/hy41/plain/icache/'; R={}
for n,lst in(('base','pack-base137-down64'),('mid','pack-base137-downsl-gate1-core2-trips2'),('new','pack-base137-downsl-gate1-core2-trips2-engram2')):
    L=launches(P+n+'.dump'); it=pack(E+'eng15/'+lst+'.txt'); at,end=layout(it); miss=[k for _,k,_ in L if k not in at]
    assert not miss,(n,set(miss)); m=walk(L,at); R[n]=(L,m,at); print(n,'launches',len(L),'image',end,'lines a step',sum(m),'of',sum((SZ[k]+63)//64 for _,k,_ in L))
    d=collections.defaultdict(list)
    for (l,k,w),x in zip(L,m): d[k].append((l,x))
    for k in('vj_hy41_q8s_one_l16','vj_hy41_q8s_one_l8','vj_hy41_lin_in4_t','vj_hy41_lin_qk','vj_hy41_lin_qk_t','vj_hy41_q8s_val_t','vj_hy41_site4_send64_mix','vj_hy41_q8_row1_nb8','vj_hy41_q8_row1_nb8_t','vj_hy41_split_last','vj_hy41_split_last_t','vj_hy41_lin_query','vj_hy41_core2_win','vj_hy41_core2_spr'):
        if k in d:
            f=lambda S:[x for l,x in d[k] if S(l)]; sp=lambda l:l==0 or l%4==1; a,b=f(lambda l:not sp(l)),f(sp)
            print('   %-28s lines %3d at set %3d | window: mean %5.1f (%d) | sparse: mean %5.1f (%d)'%(k[8:],(SZ[k]+63)//64,at[k]//64%128,sum(a)/max(1,len(a)),len(a),sum(b)/max(1,len(b)),len(b)))
