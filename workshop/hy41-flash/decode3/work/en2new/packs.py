"""packs.py   code lists of engram2 / engram2l on base137, alone and with downsl + @gate1 + @core2; each checked against the kernels of the arm's own launch list (dump)"""
B='/srv/dev-bulk/builds/hy41/'; H=B+'decode3/hand-en2/'
def make(src,line):
    out=[]
    for l in open(src):
        p=l.split(); k=p[1][8:]; nx=p[3].split(',')
        if k in('close_t','engram_parallel_t','engram_parallel_g'): continue
        S='vj_hy41_'
        if k=='q8s_one_l8': nx=[S+'site4_send64_mix']
        if k=='q8_row1_nb8': nx=[S+'site4_send64_mix',S+'engram_rows_t']+([] if line else [S+'site_engram_t'])
        if k=='q8s_one_l16' and not line: nx=[S+'site4_send64_mix',S+'site_en_mix_t']
        if k=='act': pass
        if k=='engram_rows_t': nx=[S+'site_en_kv']
        out.append((p[1],p[2],nx))
        if k=='engram_rows_t': out+=[(S+'site_en_kv','240',[S+('site_en_mix_t' if line else 'site4_send64_mix')]),(S+'site_en_mix_t','16',[S+('site_engram_t' if line else 'site4_send64_mix')]),(S+'site_engram_t','48',[S+'lin_in4_t'])]
    return out
for src,tail in((B+'draft2/eng14/pack-base137.txt',''),(B+'draft2/hand-core2/pack-base137-downsl-gate1-core2.txt','-downsl-gate1-core2')):
    for line in(0,1):
        o=make(src,line); n=H+f'pack-base137{tail}-engram2{"l" if line else ""}.txt'
        open(n,'w').write(''.join(f'PACK {a} {w} {",".join(x)}\n' for a,w,x in o)); names={a for a,_,_ in o}
        for a,w,x in o: assert all(y in names or y in('-','self') for y in x),(a,x)
        if not tail:
            r={l.split()[3] for l in open(B+f'decode3/en2/dump-en2{"l" if line else ""}') if l.startswith('LAUNCH')}; print(n.split('/')[-1],len(o),'kernels; missing',r-names,'extra',names-r)
        else: print(n.split('/')[-1],len(o),'kernels')
