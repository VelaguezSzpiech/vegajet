import os,subprocess as sp,sys,pathlib,re
base=pathlib.Path(__file__).resolve().parent
os.chdir(base.parent/'source')
os.environ.update(HOME=str(base),TMPDIR=str(base),HIP_PLATFORM='amd')
out=base/sys.argv[1]; out.mkdir(exist_ok=True)
for name in sys.argv[2:]:
    n='vj_hy41_'+name
    src=n; flags=[]
    if name.endswith('_22_18'):
        src=n[:-6]; flags=['-DVJ_HY_GFMT=22','-DVJ_HY_UFMT=18','-DVJ_HY_NAME='+n]
    elif name[-3:] in ('_23','_21','_16','_18','_22'):
        src=n[:-3]; flags=['-DVJ_HY_FMT='+name[-2:],'-DVJ_HY_NAME='+n]
    src=(''+str(out)+'/' if out==base/'before' else '')+'ops/kernels/'+src+'.hip'
    path=str(out/n)
    sp.run(['hipcc','--genco','--offload-arch=gfx906','-O3','-ffp-contract=off','-mllvm','-disable-machine-licm','--no-gpu-bundle-output','-std=c++20','-I.',*flags,src,'-o',path+'.hsaco'],check=True)
    def inspect(ext,tool,*args):
        data=sp.check_output(['/opt/rocm/llvm/bin/llvm-'+tool,*args,path+'.hsaco'],text=True)
        pathlib.Path(path+ext).write_text(data)
        return data
    meta=inspect('.meta','readelf','-n'); isa=inspect('.isa','objdump','-h','-d')
    print(name, {k:int(v) for k,v in re.findall(r'\.(\w+(?:_count|_size)):\s+(\d+)',meta)}, 'text',int(re.search(r'\.text\s+([0-9a-f]+)',isa)[1],16),'wait',isa.count('s_waitcnt'),'bar',isa.count('s_barrier'),flush=True)
