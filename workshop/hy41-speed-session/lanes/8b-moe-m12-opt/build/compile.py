from pathlib import Path
import subprocess as sp, os, sys, re, concurrent.futures
B=Path(__file__).resolve().parent
S=B.parent/'source'
os.chdir(S)
os.environ.update(TMPDIR=str(B),HOME=str(B),XDG_CACHE_HOME=str(B), HIP_PLATFORM='amd')
O=(B/sys.argv[1]).resolve(); O.mkdir(exist_ok=True)
names=re.findall(r'^vj_hy41_(?:gu_s64|down_rt)_m12_\d+(?:_18)?',Path('ops/kernels/hsaco_gates.txt').read_text(),re.M)
assert len(names)==9
if len(sys.argv)>2: names=[n for n in names if re.search(sys.argv[2], n)]
def build(n):
    prefix,fmt=n.split('_m12_'); f,_,u=fmt.partition('_'); u=u or f
    p=O/(n+'.hsaco'); src='ops/kernels/'+prefix+'_m12.hip'
    flags=['hipcc','--genco','--offload-arch=gfx906','-O3','-ffp-contract=off','-mllvm','-disable-machine-licm','-std=c++20','-I.',f'-DVJ_HY_FMT={f}',f'-DVJ_HY_UFMT={u}',f'-DVJ_HY_NAME={n}',*sys.argv[3:],src,'-o',str(p)]
    with p.with_suffix('.log').open('w') as log:
        print(*flags,file=log,flush=True)
        if sp.call(flags,stdout=log,stderr=log): print(n,'compiler error');return False
    data=p.read_bytes()
    if data.startswith(b'__CLANG_OFFLOAD_BUNDLE__'):
        import struct
        idx=32; targets=[]
        for _ in range(struct.unpack_from('<Q',data,24)[0]):
            at,len_,num=struct.unpack_from('<QQQ',data,idx);idx+=24
            if b'gfx906' in data[idx:idx+num]: targets.append(data[at:at+len_])
            idx+=num
        assert len(targets)==1 and targets[0].startswith(b'\x7fELF')
        p.write_bytes(targets[0])
    for ext,cmd in [('.isa',['llvm-objdump-18','-d','--mcpu=gfx906']),('.meta',['llvm-readelf-18','-n','-S','-W'])]:
        with p.with_suffix(ext).open('w') as out: sp.run(cmd+[p],stdout=out,check=True)
    t=p.with_suffix('.meta').read_text(); isa=p.with_suffix('.isa').read_text()
    def val(k):return int(re.search(r'\.'+k+r':\s+(\d+)',t).group(1))
    size=int(re.search(r'\.text\s+PROGBITS\s+\w+\s+\w+\s+(\w+)',t).group(1),16)
    v,s,l,pr,vs,ss=[val(k) for k in ('vgpr_count','sgpr_count','group_segment_fixed_size','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count')]
    ok=v<=40 and l<=12288 and size<24576 and pr==vs==ss==0 and not re.search(r'(?:global|buffer)_load.*\blds\b|scratch_(?:load|store)',isa)
    print(n, 'OK' if ok else 'FAIL',v,s,l,size,pr,vs,ss,*[isa.count(k) for k in ['s_barrier','s_waitcnt','ds_read','global_load','buffer_load','s_load_dwordx16']],flush=True)
    return ok
with concurrent.futures.ThreadPoolExecutor(5) as pool: sys.exit(not all(list(pool.map(build,names))))
