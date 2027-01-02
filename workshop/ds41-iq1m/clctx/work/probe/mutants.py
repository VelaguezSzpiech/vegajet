#!/usr/bin/env python3
# mutants of the watch (tools/iq_spec_watch.hpp, iq_spec_decode.hpp): each must make test_spec_pass or test_iq_prefill_flow_m6 fail
import os,shutil,subprocess,glob,concurrent.futures as cf
T='/srv/dev-bulk/builds/ds41-iq1m-clctx'; S=T+'/probe'; B=T+'/tmp/pr/mut'; w='tools/iq_spec_watch.hpp'; d='tools/iq_spec_decode.hpp'
M=[('first difference not reported',w,'if (!w.other || (first','if (true || (first'),('step number off by one',w,'const unsigned no=unsigned(i+1u);','const unsigned no=unsigned(i);'),
('other switches judged',w,'const bool eq=a.m1==now.m1 && a.m6==now.m6 && a.how==now.how;','const bool eq=true;'),('other word not seen',w,'!std::equal(x.in,x.in+std::min(x.rows,6u),y.in)','false'),
('probe stays on behind a pass',w,'if (live) StepProbe::on()=nullptr;',''),('hunt probe replaced',w,'if (!wanted() || StepProbe::on())','if (!wanted())'),('on without the variable',w,'return v && !std::strcmp(v,"1"); }\n    static bool spelled','return true; }\n    static bool spelled'),
('experts not named when small',w,'sum of the cards); or, if small, "+front','sum of the cards)"'),('cards not read behind a timed pass',d,'if (odd && b) (void)watch_cards','if (false && b) (void)watch_cards'),
('cards not read at the first difference',d,'if (w.look(no++)) (void)watch_cards','if (w.look(no++) && false) (void)watch_cards'),('replay line under the timed name',d,'step_line("SPEC REPLAY-STEP"','step_line("SPEC STEP"'),('failed pass leaves the probe on',d,'if (on) watch().stop(); } } watch_off','} } watch_off')]
O=[o for o in glob.glob(T+'/dec3b/obj/*.o') if 'iq_prefill_decode' not in o and 'iq_tile_prefill' not in o]
def one(i):
    n,f,a,b=M[i]; r=f'{B}/{i}'; shutil.rmtree(r,ignore_errors=True); os.makedirs(r)
    for x in os.listdir(S):
        if x in('tools','tests'): shutil.copytree(f'{S}/{x}',f'{r}/{x}',ignore=shutil.ignore_patterns('data'))
        elif not x.startswith('.git'): os.symlink(f'{S}/{x}',f'{r}/{x}')
    s=open(f'{r}/{f}').read(); assert s.count(a)==1,(n,s.count(a)); open(f'{r}/{f}','w').write(s.replace(a,b)); res=[]
    for t,x in(('test_spec_pass','-fno-access-control'),('test_iq_prefill_flow_m6','-DVEGAJET_CPU_ONLY')):
        c=subprocess.run(['g++','-std=c++17','-O1','-fopenmp',x,f'-I{T}/gbuild-ship/generated','-I.','-Iinclude','-Itools','-I/usr/include/libdrm',f'tests/{t}.cpp',*O,'-o','t','-lpthread','-ldl'],cwd=r,capture_output=True,text=True)
        if c.returncode: res.append('NOBUILD'); continue
        try: p=subprocess.run(['./t'],cwd=r,capture_output=True,text=True,errors='replace',timeout=200); res.append('ok' if p.returncode==0 else 'caught')
        except subprocess.TimeoutExpired: res.append('timeout')
    shutil.rmtree(r); return f"{'CAUGHT' if 'caught' in res else 'MISSED'} {n}: pass test {res[0]}, flow test {res[1]}"
with cf.ThreadPoolExecutor(4) as e:
    for l in e.map(one,range(len(M))): print(l,flush=True)
shutil.rmtree(B,ignore_errors=True)
