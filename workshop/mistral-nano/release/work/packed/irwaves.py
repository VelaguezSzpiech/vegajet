import sys,glob,json,hashlib,re; from pathlib import Path
sys.path.insert(0,'packed/ir/tools'); import gfx906 as g
hw,_=g.sealed_hw(Path('packed/ir/specs/hw/3x_mi50_gfx906.json').resolve()); R=json.load(open('packed/ir/tools/gfx906_reservations.json')); n=0
for f in sorted(glob.glob(sys.argv[1]+'/*.co')):
    rec=R.get(hashlib.sha256(open(f,'rb').read()).hexdigest(),{})
    for k in g.snapshot(Path(f))['kernels']:
        if k['name'] in rec:
            t=k['max_flat_workgroup_size']; u=-(-k['vgpr_count']//4)*4
            r=lambda v,s:g.residency(hw,v,s,k['lds_bytes'],t,0)['waves_per_cu']
            a,b=r(k['allocated_vgpr'],k['allocated_sgpr']),r(u,min(k['allocated_sgpr'],-(-k['sgpr_count']//8)*8))
            n+=1
            if a!=b: print('COSTS',k['name'],'threads groups per unit',a,'instead of',b,'lds',k['lds_bytes'],'wg',t)
print(n,'reservations checked')
