# Forecast of the switch of card 0 from the simulated launch times of sim_repack.sh (SIMULATED) and the bytes of the plan (DERIVED). Every part went 2 x there and 2 x back there.
import json,glob,struct
O='/srv/dev-bulk/builds/hy41/prefill/repack/'; b=open(O+'parts76.bin','rb'); H=struct.Struct('<IIIxxxxQ'); n=H.unpack(b.read(H.size))[1]; E=struct.Struct('<16sIIIIIIQQ'); by=[0,0,0]
for _ in range(n):
    f=E.unpack(b.read(E.size)); b.seek(f[7]+f[8],1); by[2 if f[2]==5 else 0 if f[2]<2 else 1]+=f[7]
t={'x':0.,'q':0.,'copy':0.,'wide':0.}; w=0
for f in glob.glob(O+'sim-parts-?.json'):
    for k,v in json.load(open(f))['kernels'].items():
        k=k.split('@')[0]
        c='x' if '_gu_' in k or '_down_' in k else 'q' if k.endswith(('_q8','_rows')) else 'copy' if k=='vj_hy41_repack_copy' else 'wide' if k.endswith('_widen') else None
        if c: t[c]+=v['us']*v['runs']/(2 if c=='wide' else 4)
copy=t['copy']/(by[0]+by[1]); X,Q,W=19.94*2**30,2.43*2**30,246*2**20
one=(X*(t['x']/by[0]+copy)+Q*(t['q']/by[1]+copy))/1e6; wide=W*t['wide']/by[2]/1e6
print('bytes in the simulation: experts %.0f MB, Q8 %.0f MB, routers %.0f MB'%tuple(x/1e6 for x in by)); print('SIMULATED one way, whole card 0: %.3f s to decode, %.3f s back with routers'%(one,one+wide))
