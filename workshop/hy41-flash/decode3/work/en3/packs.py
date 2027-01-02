"""packs.py   code lists of engram3 on today's lists, one fetch target per launch, or shared by the waves (SPREAD); each checked against the kernels of the arm's own launch list (dump-en3)"""
B='/srv/dev-bulk/builds/hy41/'; H=B+'decode3/hand-en3/'; S='vj_hy41_'
def make(src,spread):
    out=[]
    for l in open(src):
        w,k,n,nx=l.split(); nx=nx.split(',')
        if k in(S+'close_t',S+'engram_parallel_g'): continue
        if k==S+'q8s_one_l8': nx=[x for x in nx if x!=S+'engram_parallel_g']
        if k.startswith(S+'q8_row1_nb8'): w,nx=('SPREAD',[S+'site_engram_x' if x==S+'close_t' else x for x in nx]) if spread else ('PACK',[S+'site4_send64_mix'])
        if k==S+'engram_rows_t': nx=[S+'site_en_kv']
        out.append((w,k,n,nx))
        if k==S+'engram_rows_t': out+=[('PACK',S+'site_en_kv','160',[S+'site4_send64_mix']),('PACK',S+'site_engram_x','32',[S+'lin_in16'])]      # smallest launch: 20 groups of 8 waves on card 1
    return out
for src,name,spread,dump in(('draft2/eng16/two-nocore.txt','two-en3.txt',0,0),('draft2/eng18/nx-attn.txt','nx-attn-en3.txt',1,1),('draft2/eng18/nx-attn.txt','nx-attn-en3-1t.txt',0,1)):
    o=make(B+src,spread); open(H+name,'w').write(''.join(f'{w} {k} {n} {",".join(x)}\n' for w,k,n,x in o)); names={k for _,k,_,_ in o}
    assert all(y in names or y in('-','self') for _,_,_,x in o for y in x)
    if dump: r={l.split()[3] for l in open(B+'decode3/en3/dump-en3') if l.startswith('LAUNCH')}; print(name,len(o),'kernels; missing',r-names,'extra',names-r)
    else: print(name,len(o),'kernels')
