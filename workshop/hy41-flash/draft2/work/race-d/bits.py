"""bits.py OLD NEW.hsaco CASES   kind:pos,...   vj_hy41_lin_query against vj_hy41_core_ahead, every buffer of the launch bit by bit, random finite contents"""
import sys; from core import *
old=code(sys.argv[1],'vj_hy41_lin_query'); new=code(sys.argv[2],'vj_hy41_core_ahead'); bad=0; print('simulator',card.version(),flush=True)
for cs in sys.argv[3].split(','):
    kind,pos=cs.split(':'); scr=pos[-1]=='s'; pos=int(pos.rstrip('s')); c,p=pick(kind); ka,g,r,s,core=move(bytes.fromhex(p[8]),pos); out=[]
    ka=bytearray(ka)
    done,=struct.unpack_from('<Q',ka,48); tmp,=struct.unpack_from('<Q',ka,40)
    rng=np.random.default_rng(pos); extra=[]
    if scr: struct.pack_into('<Q',ka,192,0x700000000000); extra=[(0x700000000000,np.zeros(1<<20,np.uint8))]
    base=segs(bytes(ka),rng=rng)+extra
    for a,x in base:
        if a<=done<a+len(x): x[done-a:done-a+64]=0
    for co,k in ((old,'vj_hy41_lin_query'),(new,'vj_hy41_core_ahead')):
        m=[(a,x.copy()) for a,x in base]; f=card.launch(co,k,bytes(ka),(g*256,1,1),(256,1,1),m,threads=1,dry=False); out.append((f['us'],m))
    diff=sum(int((x!=y).sum()) for (_,x),(_,y) in zip(out[0][1],out[1][1])); wrote=sum(int((x!=y).sum()) for (_,x),(_,y) in zip(base,out[0][1]))
    lat,=struct.unpack_from('<Q',ka,24); L=[np.isfinite(x[lat-a:lat-a+4096].view(np.float32)).all() for a,x in out[0][1] if a<=lat<a+len(x)]
    bad+=diff!=0 or not wrote or not L[0]; print(f'{cs}: rows {r} sub {s} store {struct.unpack_from("<I",ka,92)[0]} keys {struct.unpack_from("<Q",ka,184)[0]!=0} {out[0][0]:.2f} -> {out[1][0]:.2f} us, bytes written {wrote}, differ {diff}, finite {L[0]}',flush=True)
print('PASS' if not bad else 'FAIL')
