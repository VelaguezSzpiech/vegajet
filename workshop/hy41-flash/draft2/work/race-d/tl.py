"""tl.py MOD[:KERNEL] KIND POS   who ends last (core, gate) and the waits of the last core group"""
import sys,os,collections; from core import *
sys.argv_=sys.argv; T='/srv/dev-bulk/builds/hy41/draft2/sl/tl/d'
m,_,over=sys.argv[1].partition(':'); kind=sys.argv[2]; pos=int(sys.argv[3]); c,p=pick(kind); k=over or 'vj_hy41_lin_query'; co=code(m,k)
ka,g,r,s,core=move(bytes.fromhex(p[8]),pos); os.environ['SIM_TL']=T; f=card.launch(co,k,ka,(g*256,1,1),(256,1,1),segs(ka),threads=1)
end=collections.defaultdict(int); beg={}
for l in open(f'{T}.{g}'):
    a=l.split(); q=int(a[0]); end[q]=max(end[q],int(a[3])); beg.setdefault(q,int(a[2]))
for n,z in (('core',range(core)),('store+gate',range(core,g))):
    e=sorted(end[q]/1725 for q in z if q in end); print(n,len(e),'start %.1f-%.1f'%(min(beg[q] for q in z)/1725,max(beg[q] for q in z)/1725),'end first %.1f median %.1f 90%% %.1f last %.1f'%(e[0],e[len(e)//2],e[len(e)*9//10],e[-1]))
print(kind,pos,'us %.2f'%f['us'],{k:round(f[k],2) for k in ('dram_b','l2_b','vmem','ta','at_once','waves_simd','stall_mem')})
