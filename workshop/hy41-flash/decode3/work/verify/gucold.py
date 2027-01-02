"""gucold.py F K..  gate/up of several rows, code free / L2 / card memory (harness split/work/gu, simulator copy simcold)."""
import sys,os; F,*K=sys.argv[1:]; os.environ['F']=F; C='/srv/dev-bulk/builds/hy41/decode3/simcold'; sys.path[:0]=[C]
import card; assert card.HERE==C
sys.path.insert(1,'/srv/dev/projects/hy41-flash/split/work/gu'); sys.argv=['x','base','x','2']; import gu; assert gu.card.HERE==C
T='/srv/dev-bulk/builds/hy41/decode3/verify/rec/gu.rec'; n=f'vj_hy41_gu_s64_rows_{F}_o'
for k in map(int,K):
    gu.run(gu.isa.Code(gu.B+f'split9/engrt/mod/{n}.hsaco'),n,k,0,128,save=T); r=card.Stored(T).play([dict(dram=520.,fetch=x) for x in (0,14,114)]); os.remove(T)
    print(F,k,'free %.2f L2 %.2f card memory %.2f'%tuple(x['us'] for x in r),flush=True)
