"""onecold.py   ffn_out of one row (vj_hy41_q8_row1_nb8_t) with code free / L2 / card memory."""
import sys; sys.argv=['x']; C='/srv/dev-bulk/builds/hy41/decode3/simcold'; sys.path[:0]=[C,'/srv/dev/projects/hy41-flash/decode3/work/en2new']
import card,struct,os,numpy as np; import isa; assert card.HERE==C
l=next(l.split() for l in open('/srv/dev-bulk/builds/hy41/split9/krow/e1.txt') if 'q8_row1_nb8' in l and l.split()[4]=='ffn'); a=bytes.fromhex(l[8]); w,x,y=struct.unpack_from('<3Q',a); g=int(l[5]); T='/srv/dev-bulk/builds/hy41/decode3/verify/rec/one.rec'
z=lambda n:np.zeros(n,'u1'); card.launch(isa.Code('/srv/dev-bulk/builds/hy41/split9/engrt/mod/vj_hy41_out_t.hsaco'),'vj_hy41_q8_row1_nb8_t',a,(g*int(l[7]),1,1),(int(l[7]),1,1),[(w,z(12<<20)),(x,z(1<<16)),(y,z(1<<16))],threads=1,dry=False,save=T)
print(l[3:8],[round(r['us'],2) for r in card.Stored(T).play([dict(dram=520.,fetch=f) for f in (0,14,114)])]); os.remove(T)
