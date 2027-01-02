import subprocess,sys,re,glob
R='/opt/rocm-6.4.1/llvm/bin/llvm-readelf'
g={l.split()[0]:l.split()[1:] for l in open('ops/kernels/hsaco_gates.txt') if l.strip() and l[0]!='#'}
bad=0
for f in sorted(glob.glob(sys.argv[1]+'/*.hsaco')):
    n=subprocess.run([R,'--notes',f],capture_output=True,text=True).stdout
    sym={p[7]:int(p[2],0) for p in (l.split() for l in subprocess.run([R,'-sW',f],capture_output=True,text=True).stdout.splitlines()) if len(p)==8 and p[3]=='FUNC'}
    sz={p[7]:int(p[2],0) for p in (l.split() for l in subprocess.run([R,'-sW',f],capture_output=True,text=True).stdout.splitlines()) if len(p)==8 and p[3]=='FUNC'}
    seen=set()
    for k in [k for k in re.split(r'\n  - ',n)[1:] if '.symbol' in k]:
        q=lambda x:re.search(r'\.'+x+r': +(\S+)',k).group(1)
        s=q('symbol').replace('.kd',''); v,p,sp=int(q('vgpr_count')),int(q('private_segment_fixed_size')),int(q('sgpr_spill_count'))
        seen.add(s)
        lim={'stream':48,'tiled':64}.get(g.get(s,['?'])[0],0); ok=0<v<=lim and p==0 and sp==0 and int(q('vgpr_spill_count'))==0 and 0<sz.get(s,1<<30)<24576
        bad+=not ok
        if not ok: print('FAIL',f.split('/')[-1],s,v,lim,p,sp,sz.get(s))
    if not seen or any(s.startswith('vj_') and s not in seen for s in sym):
        print('FAIL missing metadata',f,sorted(set(sym)-seen));bad+=1
print('kernels that the loader would refuse:',bad)
sys.exit(int(bad!=0 or not glob.glob(sys.argv[1]+'/*.hsaco')))
