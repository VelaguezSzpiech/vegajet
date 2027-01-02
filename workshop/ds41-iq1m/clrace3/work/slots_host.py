"""slots_host.py OUT: the experts from RAM of every step and layer (routes p12k, steps of the third pass of slots1mb) for slots_host.cpp: 'step layer expert bytes'"""
import io,contextlib,sys
with contextlib.redirect_stdout(io.StringIO()): import slots_auto as A,slots1m as S,slots1m_steps as Z
Z.seq=[x[:3] for x in A.passes['p1m'][2][1]]
with open(sys.argv[1],'w') as f:
    for i,(on,r,s) in enumerate(Z.refs(A.w,192,False)):
        for L in range(40):
            for (l,e) in s[L]: f.write(f'{i} {l} {e} {int(S.mb[L]*1e6)}\n')
