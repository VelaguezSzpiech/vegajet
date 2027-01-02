# tile_mut.py : injects one error at a time into a copy of the tile code, the far part of the bounds test must fail every time
import os,subprocess,shutil,sys
W='/srv/dev/projects/ds41-iq1m/clctx/work'; D=W+'/tmp/mut'; os.makedirs(D+'/core',exist_ok=True)
src=open(W+'/tile/core/ds41_iq1m_tile.hpp').read()
M=[("query of group 0","c.m(r,at.iqf)+i*16384ull; a.p[1]","c.m(r,at.iqf)+i*16384ull+(i?16384:0); a.p[1]"),
("weights of group 0","a.p[1]=c.m(r,at.iw)+i*128ull; a.p[2]","a.p[1]=c.m(r,at.iw); a.p[2]"),("picks of group 0","const uint64_t pick=c.m(r,at.pick)+(f+i)*2048ull;","const uint64_t pick=c.m(r,at.pick)+f*2048ull;"),
("first word of a group","a.u[0]=q; a.u[1]=stride; a.u[2]=pos+f+i;","a.u[0]=q; a.u[1]=stride; a.u[2]=pos+f;"),
("group one row too large","group=unsigned(uint64_t(at.own)*T::key_rows/stride)","group=unsigned(uint64_t(at.own)*T::key_rows/stride)+1"),
("row length from the first row","const unsigned n=pos+at0+i+1; const","const unsigned n=pos+at0+1; const"),
("blocks of the row before","m(r,at.blk)+uint64_t(at0+i)*at.blk_keys","m(r,at.blk)+uint64_t(at0+i?at0+i-(layer>20):0)*at.blk_keys"),
("layer 24 without blocks","layer==20?1u:2u,8,2048}","layer==20?1u:0u,8,2048}"),
("grid too short","far=(pos+f+i+q)/ratio;","far=(pos+f+i)/ratio;"),
("state mark forgotten","if (more && replay) e.lower_only_=true;",""),
("mark not taken off","e.seq_pos_=pos+n; e.lower_only_=false; return true;","e.seq_pos_=pos+n; return true;"),
("block room one row short","take(uint64_t(blk_rows)*blk_keys); bytes=at; }","take(uint64_t(blk_rows-16)*blk_keys); bytes=at; }"),
("guard of the selector gone","if (ratio==1 && keys>TileLayout::key_rows) {","if (false) {"),
("old launch for long tiles","if (wide) {","if (wide && ratio==1) {"),
]
I=['-I',D,'-I',W+'/gtile/generated','-I',W+'/tile','-I',W+'/tile/include','-I',W+'/tile/tools','-I/usr/include/libdrm']
F="bpe_tokenizer ds41_iq1m_kfd_backend ds41_iq1m_loader ds41_iq1m_plan ds41_iq1m_runtime gguf_reader gpu_select grid_planner host_preflight hsaco_bundle hsaco_gate kfd_runtime pretok_families quant_repacker tokenizer vram_planner vjpack_manifest".split()
env=dict(os.environ,TMPDIR=W+'/tmp',VJ_ONLY_FAR='65536'); T=D+'/test.cpp'; nice=['taskset','-c','0-8,12-20','nice','-n19']; bad=0
shutil.copy(W+'/tile/tests/test_iq_tile_bounds.cpp',T)
for name,a,b in [("no error (control)","","")] + [m for m in M if len(sys.argv)<2 or any(x in m[0] for x in sys.argv[1:])]:
    if a: assert src.count(a)==1,(name,src.count(a))
    open(D+'/core/ds41_iq1m_tile.hpp','w').write(src.replace(a,b) if a else src)
    p=subprocess.run(nice+['g++','-std=c++17','-O1','-fopenmp',*I,'-o',D+'/t',T]+[f'{W}/objt/{f}.o' for f in F]+['-lpthread','-ldl'],env=env,capture_output=True,text=True)
    if p.returncode: print('BUILD',name,p.stderr[-400:]); bad+=1; continue
    r=subprocess.run(nice+[D+'/t',W+'/mod/t1'],env=env,capture_output=True,text=True,timeout=900); out=[l for l in (r.stdout+r.stderr).split('\n') if ('FAIL' in l or 'FAR ' in l)]
    right=(r.returncode==0)==(not a); bad+=not right; print('ok  ' if right else 'BAD ',name,'| rc',r.returncode,'|',' / '.join(out[-2:])[:210],flush=True)
print('PASS' if not bad else 'FAIL'); shutil.rmtree(D); sys.exit(bool(bad))
