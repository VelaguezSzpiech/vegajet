"""faults.py: own planted faults in the watch of 44921f7f and own cases (given text, two texts of one length), test_spec_pass; one compile at a time."""
import subprocess,os,shutil,re
T='/srv/dev-bulk/builds/ds41-iq1m-clctx'; Z='/srv/dev-bulk/builds/ds41-iq1m-clrace3'; A=Z+'/audit_pr'; N=A+'/src'
w='tools/iq_spec_watch.hpp'; d='tools/iq_spec_decode.hpp'
objs=[f'{T}/dec3b/obj/{o}' for o in sorted(os.listdir(T+'/dec3b/obj')) if o.endswith('.o') and 'iq_prefill_decode' not in o and 'iq_tile_prefill' not in o]
F=[('none',[]),('1 compared with a pass of another text',[(w,'if (a.text!=now.text) continue; ','')]),('2 Engram row of the next place',[(d,'rows.slot[l][(pos+i)%rows','rows.slot[l][(pos+i+1u)%rows')]),
('3 order of experts and M25 form not asked',[(d,'return unsigned(m6::M6RoutePacker::ordered_overlap())|unsigned(m6::M6FfnStep::m25_fast())<<1;','return 0u;')]),('4 goes on behind a step that kept other rows',[(w,'if (x.keep!=y.keep) { ++i; break; }','')]),
('5 word of the step from the given text, not the own one',[(d,'const auto& own=r.own.empty()?r.ids:r.own;\n','const auto& own=r.ids;\n')])]
OWN='''    {   // clrace3: a given text with a forced word; a second text of the same length; both silent
        ::setenv("VJ_SPEC_PROBE","1",1); spec::watch().seen.clear(); spec::ScriptedDrafter none; ram::ConfidenceConfig plain; plain.max_depth=0; spec::Prompt a{"A",p.ids},c{"C",p.ids}; c.ids[290]^=1;
        const auto go=[&](const spec::Prompt& t,const char* tag,spec::Run& r){ err.clear(); r=spec::Run{}; return spec::pass(dev,e,b,session,rows,none,t,40u,ram::Head::raw,plain,r,err,nullptr,0u,-1,tag); };
        const auto re=[&](const spec::Prompt& t,const spec::Run& r,size_t last){ std::vector<float> row; spec::ReplaySide side; err.clear(); spec::watch().next="plain-A"; return spec::replay(dev,e,b,session,rows,t,r,last,-1,false,row,side,err); };
        spec::Run x,y,z; s=printed([&]{ want(go(a,"plain",x) && go(c,"plain",y) && go(c,"plain-again",z) && re(c,z,30),"own: two texts",err); }); want(!has(s,"DIFFERENCE") && has(s,"plain-again C: 39 of 39") && has(s,"plain-A C: 30 of 30"),"own: another text is never the reference",s);
        auto text=x.ids; text[20]=text[20]==5?6:5; auto& st2=spec::same_text(); st2.on=true; st2.texts={{"A",text}}; s=printed([&]{ want(go(a,"plain",y) && go(a,"plain-again",z) && re(a,*z.whole,35),"own: given text",err); }); const std::string s1=s;
        st2.texts={{"A",text},{"C",text}}; spec::watch().seen.clear(); s=printed([&]{ want(go(a,"plain",y) && go(c,"plain",z),"own: the same written words behind two texts",err); }); st2=spec::SameText{}; want(!has(s,"DIFFERENCE") && has(s,"plain-sametext C: 39 steps kept, no earlier pass"),"own: the same words behind another text are no reference",s); s=s1;
        want(!has(s,"DIFFERENCE") && has(s,"plain-again-sametext A: 39 of 39") && has(s,"plain-A A: 35 of 35"),"own: a given text with a forced word is silent",s); ::unsetenv("VJ_SPEC_PROBE"); }
'''
I=[f'-I{T}/gbuild-ship/generated','-I.','-Iinclude','-Itools','-I/usr/include/libdrm']; ev=dict(os.environ,OMP_NUM_THREADS='1',TMPDIR=Z+'/tmp')
for own in (True,):
  for n,ch in F:
    g=A+'/g'; shutil.rmtree(g,ignore_errors=True); os.makedirs(g)
    for k in ('include','ops','core'): os.symlink(f'{N}/{k}',f'{g}/{k}')
    for k in ('tools','tests'): shutil.copytree(f'{N}/{k}',f'{g}/{k}',ignore=shutil.ignore_patterns('data'))
    for f,a,b in ch: s=open(f'{g}/{f}').read(); assert s.count(a)==1,(n,s.count(a)); open(f'{g}/{f}','w').write(s.replace(a,b))
    if own: f=g+'/tests/test_spec_pass.cpp'; s=open(f).read(); m='    std::filesystem::remove_all(at);'; assert s.count(m)==1; open(f,'w').write(s.replace(m,OWN+m))
    c=subprocess.run(['nice','taskset','-c','0-8,12-20','g++','-std=c++17','-O1','-fopenmp','-fno-access-control',*I,'tests/test_spec_pass.cpp',*objs,'-o','t','-lpthread','-ldl'],cwd=g,capture_output=True,text=True,env=ev)
    if c.returncode: print(n,'COMPILE',re.findall('error.*',c.stderr)[:1],flush=True); continue
    r=subprocess.run(['setarch','-R','./t'],cwd=g,capture_output=True,text=True,errors='replace',env=ev,timeout=600)
    print('lane test + own cases' if own else 'lane test',n,'rc',r.returncode,[l[:300] for l in r.stdout.split('\n') if l.startswith('FAIL ')][:2],flush=True)
shutil.rmtree(A+'/g')
