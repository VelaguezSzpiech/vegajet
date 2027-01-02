import os,shutil,subprocess,concurrent.futures as cf
T='/srv/dev-bulk/builds/ds41-iq1m-clctx'; A=T+'/audit_s1'; S='/srv/dev-bulk/builds/ds41-iq1m-clrace3/stack1'; d='tools/iq_spec_decode.hpp'; c='core/offload/ram_cache.hpp'
W='for (unsigned k=0;k<3;k++) if (!b.sync_rank(k)) { err="new text'
M=[('none',d,W,W,['test_chat_run'])]+[(f'wait missing on card {x}',d,W,W.replace('if (!b',f'if (k!={x}u && !b'),['test_chat_run','test_spec_pass']) for x in (0,1,2)]
M+=[('wait behind reopen',d,'auto* const c=session.get(); const auto z=c?c->reopen():ram::Result::invalid; if (z','auto* const c=session.get(); const auto z=c?c->reopen():ram::Result::invalid; world_wait(b); if (z',[]),
 ('end line ignored',d,'if (!room) { if (!err.empty())','if (false && !room) { if (!err.empty())',['test_spec_stack','test_chat_run','test_spec_pass','room'])]
def one(i):
    n,f,a,b,ts=M[i]; r=f'{A}/m{i}'; shutil.rmtree(r,ignore_errors=True); os.makedirs(r)
    for x in os.listdir(S):
        if x in('tools','tests'): shutil.copytree(f'{S}/{x}',f'{r}/{x}',ignore=shutil.ignore_patterns('data'))
        elif not x.startswith('.git'): os.symlink(f'{S}/{x}',f'{r}/{x}')
    s=open(f'{r}/{f}').read(); assert s.count(a)==1,(n,s.count(a)); open(f'{r}/{f}','w').write(s.replace(a,b)); res=[]
    for t in ts:
        src=f'{A}/room.cpp' if t=='room' else f'tests/{t}.cpp'
        subprocess.run(['bash',A+'/build.sh',src,f'{r}/t_{t}',r]); 
        if not os.path.exists(f'{r}/t_{t}'): res.append(t+' NOBUILD'); continue
        ev={k:v for k,v in os.environ.items() if not k.startswith('VJ_')}; ev.update(OMP_NUM_THREADS='1',TMPDIR=T+'/tmp')
        p=subprocess.run(['setarch','-R',f'{r}/t_{t}'],cwd=r,capture_output=True,text=True,errors='replace',env=ev,timeout=900); l=[x for x in p.stdout.split('\n') if x.startswith('FAIL') or 'one byte less  ' in x and 'ok=1' in x]
        res.append(f"{t} {'passes' if p.returncode==0 and not l else 'CAUGHT '+str(len(l))}")
    shutil.rmtree(r); return n+': '+', '.join(res)
with cf.ThreadPoolExecutor(3) as e:
    for l in e.map(one,[i for i in range(len(M)) if M[i][4]]): print(l,flush=True)
