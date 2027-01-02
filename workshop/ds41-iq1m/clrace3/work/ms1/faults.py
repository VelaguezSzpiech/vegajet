"""faults.py SET : planted faults in copies of stack1; which test notices. One compile at a time."""
import subprocess,os,shutil,re,sys
T='/srv/dev-bulk/builds/ds41-iq1m-clctx'; Z='/srv/dev-bulk/builds/ds41-iq1m-clrace3'; N=Z+'/stack1'; g=Z+'/stack1b/g'; S='tools/iq_spec_decode.hpp'; H='tools/iq_chat_run.hpp'; C='core/offload/ram_cache.hpp'
SETS={'1':('spec_stack',[('none',[]),('p8 not switched on',[(S,' s.p8=give("VJ_IQ_DENSE_P8","1"); return true;',' return true;')]),('named value overwritten',[(S,'return env(n).empty() && !::setenv(n,x,1);','return !::setenv(n,x,1);')]),
 ('off has no effect',[(S,'if (!v.empty()) { s.off="VJ_SPEC_STACK=off"; return true; }','')]),('two sizes with a number of slots',[(S,'s.split=RamImage::wants_auto() && give(','s.split=give(')]),
 ('repeat check without the form of the matrices',[(S,'    if (dense_r64::swaps() && !session.dense_form((m1&m6&flowsw::kDenseP8)!=0u,err)) return false; //','    //')])])}
exec(open(os.path.dirname(os.path.abspath(__file__))+'/faults_more.py').read()) if os.path.exists(os.path.dirname(os.path.abspath(__file__))+'/faults_more.py') else None
objs=[f'{T}/dec3b/obj/{o}' for o in sorted(os.listdir(T+'/dec3b/obj')) if o.endswith('.o') and 'iq_prefill_decode' not in o and 'iq_tile_prefill' not in o]
ev={k:v for k,v in os.environ.items() if not k.startswith('VJ_')}; ev.update(OMP_NUM_THREADS='1',TMPDIR=Z+'/tmp')
test,F=SETS[sys.argv[1]]
for n,ch in F:
    shutil.rmtree(g,ignore_errors=True); os.makedirs(g)
    for k in ('include','ops','planner','models'): 
        if os.path.exists(f'{N}/{k}'): os.symlink(f'{N}/{k}',f'{g}/{k}')
    for k in ('tools','tests','core'): shutil.copytree(f'{N}/{k}',f'{g}/{k}',ignore=shutil.ignore_patterns('data'))
    for f,a,b in ch: s=open(f'{g}/{f}').read(); assert s.count(a)==1,(n,s.count(a)); open(f'{g}/{f}','w').write(s.replace(a,b))
    c=subprocess.run(['nice','taskset','-c','0-8,12-20','g++','-std=c++17','-O1','-fopenmp','-fno-access-control',f'-I{T}/gbuild-ship/generated','-I.','-Iinclude','-Itools','-Itests','-I/usr/include/libdrm',f'tests/test_{test}.cpp',*objs,'-o','t','-lpthread','-ldl'],cwd=g,capture_output=True,text=True,env=ev)
    if c.returncode: print(n,'COMPILE',re.findall('error.*',c.stderr)[:1],flush=True); continue
    try: r=subprocess.run(['setarch','-R','./t'],cwd=g,capture_output=True,text=True,errors='replace',env=ev,timeout=900)
    except subprocess.TimeoutExpired: print(n,'timeout'); continue
    l=[x[:200] for x in r.stdout.split('\n') if x.startswith('FAIL')]; print(('passes' if r.returncode==0 else 'CAUGHT'),n,len(l),l[:1],flush=True)
shutil.rmtree(g)
