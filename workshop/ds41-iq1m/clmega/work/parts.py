#!/usr/bin/env python3
"""parts.py TRACE ROWS ARMS(csv): per card and place in the layer chain: launches per step, mean us, sum per step, explicit words of the arguments that tell the size."""
import sys,collections,struct
F,rows,arms=sys.argv[1],int(sys.argv[2]),set(map(int,sys.argv[3].split(',')))
A=collections.defaultdict(lambda:[0,0.0]); S=set(); cur=None
for l in open(F):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M': cur=(int(t[1]),int(t[2])); prev={}
    elif t[0]=='P' and t[4]!='BARRIER' and cur[1]==rows and cur[0]//1000 in arms:
        S.add(cur); r=int(t[2]); n=t[4].split('@')[0].replace('vj_ds41_iq1m_','').replace('_f32','')
        k=(r,n,int(t[5])//int(t[7]),int(t[6]),int(t[7]),prev.get(r,'-')); prev[r]=n
        A[k][0]+=1; A[k][1]+=(int(t[11])-int(t[10]))/25
n=len(S); print(n,'steps')
for k,(c,u) in sorted(A.items(),key=lambda x:(x[0][0],-x[1][1])):
    if u/n>=60: print(f'card {k[0]} {k[1]:22} {k[2]:4}x{k[3]:2} wg{k[4]:4} after {k[5]:18} {c/n:6.1f} launches {u/c:7.2f} us {u/n:7.0f} us/step')
