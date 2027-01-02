"""faults.py: planted faults in copies of 9fa4a7b0 (VJ_SPEC_PACED), test_spec_pass and test_spec_long. CPU only."""
import subprocess,os,re,shutil,concurrent.futures as cf
T='/srv/dev-bulk/builds/ds41-iq1m-clctx'; Z='/srv/dev-bulk/builds/ds41-iq1m-clrace3'; A=Z+'/audit_sb'; N=A+'/src'; S='tools/iq_spec_decode.hpp'; L='tools/iq_spec_long.hpp'
O=[f'{T}/dec3b/obj/{o}' for o in sorted(os.listdir(T+'/dec3b/obj')) if o.endswith('.o') and 'iq_prefill_decode' not in o and 'iq_tile_prefill' not in o]
F={'none':[],
'1 on without being asked':[(S,'if (on.empty() || on=="0") return true;','if (on=="0") return true;'),(S,'if (on!="1" || !env("VJ_SPEC_LONG").empty()','if ((on!="1" && !on.empty()) || !env("VJ_SPEC_LONG").empty()')],
'2 read again in every pass':[(S,'if (p.place && !p.place->base) {','if (p.place && (p.place->base=nullptr,p.place->readings=0,true)) {')],
'3 no rests while reading':[(S,'feed(*target,head,none,err,0u,[&](uint32_t at){ return LongPlace::pace(at,err); })','feed(*target,head,none,err,0u)')],
'4 one word of the beginning read wrong':[(S,'const std::vector<int32_t> head(p.ids.begin(),p.ids.end()-LongPlace::window); uint32_t none=0;','std::vector<int32_t> head(p.ids.begin(),p.ids.end()-LongPlace::window); head[40]^=1; uint32_t none=0;')],
'5 later passes begin behind the whole text of the first':[(L,'if (!put(*base) || !t.resume_at(base->pos,ids.data()))','if (!put(readings?start:*base) || !t.resume_at((readings?start:*base).pos,ids.data()))')],
'6 bits of the first reading not put back':[(L,'if (!put(start)) { err="cannot return to the beginning"; return false; }\n        now=next; return true;','now=next; return true;')],
'7 no new target after the reading':[(S,'        target.reset(); target=empty_target(dev,e,b,session,rows,drafter,r,err,tl_file,tl_arm,force_engram_ahead); if (!target) return nullptr;\n    }\n    if (p.place) {','    }\n    if (p.place) {')]}
def one(x):
    i,(n,ch)=x; d=f'{A}/f{i}'; shutil.rmtree(d,ignore_errors=True); os.makedirs(d); [os.symlink(f'{N}/{k}',f'{d}/{k}') for k in ('core','include','ops')]; [shutil.copytree(f'{N}/{k}',f'{d}/{k}') for k in ('tools','tests')]
    for f,a,b in ch:
        s=open(f'{d}/{f}').read()
        if s.count(a)!=1: shutil.rmtree(d); return n,f'PLANT count {s.count(a)}: {a[:50]}'
        open(f'{d}/{f}','w').write(s.replace(a,b))
    r=[]; e={k:v for k,v in os.environ.items() if not k.startswith('VJ_')}; e.update(TMPDIR=Z+'/tmp',OMP_NUM_THREADS='1')
    for t,fl in (('test_spec_pass',[]),('test_spec_long',['-DVEGAJET_CPU_ONLY'])):
        c=subprocess.run(['nice','taskset','-c','0-8,12-20','g++','-std=c++17','-O1','-fopenmp','-fno-access-control',*fl,f'-I{T}/gbuild-ship/generated','-I.','-Iinclude','-Itools','-I/usr/include/libdrm',f'tests/{t}.cpp',*O,'-o','t','-lpthread','-ldl'],cwd=d,env=e,capture_output=True,text=True)
        if c.returncode: r.append(t+' COMPILE '+' '.join(re.findall(r'error.*',c.stderr)[:1])[:150]); continue
        q=subprocess.run(['setarch','-R',d+'/t'],cwd=d,env=e,capture_output=True,text=True,errors='replace',timeout=600); g=[l for l in (q.stdout+q.stderr).split('\n') if re.search(r'^FAIL|Assert',l)]; r.append(f'{t} rc={q.returncode} '+(g[0][-120:] if g else ''))
    shutil.rmtree(d); return n,' | '.join(r)
with cf.ThreadPoolExecutor(4) as x:
    for n,o in x.map(one,enumerate(F.items())): print(n,'->',o,flush=True)
print('FAULTSDONE')
