"""heads.py   arms 'new' of heads64a (64 rows, card 0, fastest time MEASURED) in the kernel simulator: how does card minus simulator grow with the number of pieces (waves, sums in memory)?"""
import iso,re,struct,run
M={(m[1],int(m[2])):(float(m[3])+float(m[4]))/2 for m in re.finditer(r'^((?:q_b|k_b|v_b) (?:window|sparse)|routed_up) new +(\d+) +forwards +[\d.]+ +([\d.]+)  backwards +[\d.]+ +([\d.]+)',open('../../../split/work/cards/heads64a.log',errors='replace').read(),re.M)}
import os
def shapes():      # rows, cols, stride, groups, mats of the launches as they stand in the list of way 26 (values, q_b, routed up run in the same kernel there)
    o={}
    for l in open('../trace/lists/bundle.txt'):
        h,t=l.rstrip('\n').split('|',1); w,ka=t.rsplit(' ',1); q=h.split()
        if 'diag' in q[-1] and w in('values','q_b','routed up') and q[1]=='256':
            b=bytes.fromhex(ka); r=struct.unpack_from('<I',b,88)[0]; st=struct.unpack_from('<I',b,152)[0]; cols,xc,g,m,n,_=struct.unpack_from('<6I',b,184); o.setdefault((w,g),(r,cols,st,g,m))
    return o
if __name__=='__main__':
    S=shapes(); print(S); V=dict(model={},l1l2=dict(l1_plain=1,l2_shift=2,l2_hash=0),tlb=dict(tlb=32,tlb_page=12,tlb_miss=30),nomem=run.free)
    for (n,ch),us in sorted(M.items()):
        w='values' if n[0]=='v' else 'q_b' if n[0]=='q' else 'routed up' if n[0]=='r' else None
        c=[v for k,v in S.items() if k[0]==w]
        if not c: continue
        r,cols,st,g,m=max(c,key=lambda v:v[3]) if 'sparse' not in n else min(c,key=lambda v:v[3])
        if ch>cols: continue
        b=bytearray(iso.args(1,cols//ch,st,r,cols,g)[0]); struct.pack_into('<I',b,196,m); k=r//64*g*(cols//ch); v=iso.sim(bytes(b),k,V); print('%-11s piece %4d waves %4d MB of sums %4.1f MEASURED %5.0f '%(n,ch,k,k*8192/1e6,us)+' '.join('%s %.0f'%(a,x['us']) for a,x in zip(V,v))+' excess %.0f'%(us-v[0]['us']),flush=True)
