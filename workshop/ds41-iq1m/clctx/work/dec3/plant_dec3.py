"""plant_dec3.py: the faults that the audit of 231dd77c could plant without a test noticing, each once in a copy of dec3. Caught = the named test or the dry runs of book_dec3.sh fail; 'none' must pass."""
import subprocess,os,shutil,concurrent.futures as cf
T='/srv/dev-bulk/builds/ds41-iq1m-clctx'; D=T+'/dec3b'; N=T+'/dec3'; S='tools/iq_spec_decode.hpp'; X='tools/iq_prefill_decode.cpp'; H='tools/iq_chat_run.hpp'; N1='core/ds41_iq1m_switch_needs.hpp'
objs=[f'{D}/obj/{o}' for o in sorted(os.listdir(D+'/obj')) if o.endswith('.o') and 'iq_prefill_decode' not in o and 'iq_tile_prefill' not in o]
line='std::fprintf(stderr,"MEASURED SPEC %s %s prompt=%zu tokens=0 steps=0: nothing written behind the first word\\n",what,p.name.c_str(),p.ids.size()); return; }'
call='const size_t outside=spec::beside_experts(is_chat,is_spec,'
F=[('none','both',[]),
('same-text check removed from verify()','test_spec_pass',[(S,'if (ok && !same.put(at,n,next)) {','if (0) {')]),
('report() asks for zero steps before the given text','test_spec_pass',[(S,'    if (r.whole) { // a pass','    if (!r.steps) { '+line+'\n    if (r.whole) { // a pass')]),
('a given text printed as a real pass','test_spec_pass',[(S,'(std::string(what)+"-sametext").c_str()','what')]),
('extra switches lost for M6 only','test_spec_pass',[(S,'t.opt_m6=m[1]|arm_extra().m6;','t.opt_m6=m[1];')]),
('extra switches lost in the pass and in its check','test_spec_pass',[(S,'t.opt_m1=m[0]|arm_extra().m1; t.opt_m6=m[1]|arm_extra().m6;','t.opt_m1=m[0]; t.opt_m6=m[1];'),(S,'    m1|=arm_extra().m1; m6|=arm_extra().m6;\n','')]),
('chat with auto accepted, in the function','test_chat_run',[(H,'(chat || !spec || !draft_known)','(!spec || !draft_known)')]),
('everything booked with 938 MB, in the function','test_chat_run',[(H,'chat?kChatReserve:kSpecReserve','kChatReserve')]),
('everything booked with 200 MiB, in the function','test_chat_run',[(H,'return auto_slots?RamImage::auto_reserve:chat?kChatReserve:kSpecReserve;','return RamImage::auto_reserve;')]),
('main(): --chat with auto accepted','main',[(X,call,'const size_t outside=spec::beside_experts(is_chat && !auto_slots,is_spec,')]),
('main(): everything booked with 938 MB','main',[(X,call,'const size_t outside=!auto_slots?spec::kChatReserve:spec::beside_experts(is_chat,is_spec,')]),
('main(): everything booked with 200 MiB','main',[(X,call,'const size_t outside=!auto_slots?RamImage::auto_reserve:spec::beside_experts(is_chat,is_spec,')]),
('verify() does not take the switches of the pass','test_spec_pass',[(S,'if (has_width_opt) flowsw::mask() = step_switches(','if (0) flowsw::mask() = step_switches(')]),
('verify() takes the switches of one row for all','test_spec_pass',[(S,'step_switches(opt_m1,opt_m6,n,','step_switches(opt_m1,opt_m1,n,')]),
('verify() does not give the switches back','test_spec_pass',[(S,'        if (has_width_opt) flowsw::mask() = saved_opt;\n        return ok;','        return ok;')]),
('the start line shows the one-row set twice','test_spec_arms',[(S,'"+flowsw::text(i?m6:m1)+"\\n"','"+flowsw::text(m1)+"\\n"'),(S,'(unsigned long long)(i?m6:m1)','(unsigned long long)m1')]),
('the same, names only, in the program','main',[(S,'"+flowsw::text(i?m6:m1)+"\\n"','"+flowsw::text(m1)+"\\n"')]),
('first kernel check without the kernels of the decode sets','main',[(X,'wanted|=m1|m6; std::fputs','std::fputs')]),
('repeat() runs with the switches of the process','test_spec_pass',[(S,'flowsw::mask()=step_switches(m1,m6,k,pos);','flowsw::mask();')]),
('repeat() does not give the switches back','test_spec_pass',[(S,'~Back() { flowsw::mask()=v; }','~Back() {}')]),
('repeat() names gudeal without one expert order','test_spec_pass',[(S,'m6&=~flowsw::kGuDeal;','(void)0;')]),
('no refusal of any environment','test_spec_arms',[(S,'for (const auto x:m) if (const std::string w=flowsw::blocked(x);!w.empty()) { err=w; return false; }','')]),
('only the one-row set is looked at','test_spec_arms',[(S,'for (const auto x:m) if (const std::string w=flowsw::blocked(x)','for (const auto x:{m[0]}) if (const std::string w=flowsw::blocked(x)')]),
('flow path not asked for','main',[(N1,'std::strcmp(env("VJ_IQ_VERIFY_FLOW"), "1") != 0','false')]),
('code copy not asked for','main',[(N1,'std::strcmp(env("VJ_CODE_BOTH"), "1") != 0','false')]),
('planar layout accepted','main',[(N1,"*env(\"VJ_IQ_PLANAR\") == '1'",'false')]),
('planar Q1 layout accepted','main',[(N1,"*env(\"VJ_IQ_PLANAR_Q1\") == '1'",'false')]),
('expert order 0 accepted','main',[(N1,'zero("VJ_IQ_EXPERT_ORDER")','false')]),
('arms from 100 on without named sets','main',[(X,'if (spec::env("VJ_SPEC_OPT_M1").empty() || spec::env("VJ_SPEC_OPT_M6").empty())','if (0)')]),
('what arms from 100 on add is not looked at','main',[(X,'for (const auto m:{m1|x.m1,m6|x.m6})','for (const auto m:{m1,m6})')]),
('no line for a VJ_FLOW_OPT that is not followed','test_spec_arms',[(S,'if (const char* v=std::getenv("VJ_FLOW_OPT"); v && *v)','if (const char* v=std::getenv("VJ_FLOW_OPT"); v && !v)')])]
e={k:v for k,v in os.environ.items() if not k.startswith('VJ_')}; e.update(OMP_NUM_THREADS='1',TMPDIR=T+'/tmp')
def sh(c,d): return subprocess.run(c,cwd=d,env=e,capture_output=True,text=True,errors='replace',timeout=900)
def one(x):
    i,(n,w,ch)=x; d=f'{T}/tmp/plant{i}'; shutil.rmtree(d,ignore_errors=True); os.makedirs(d); [os.symlink(f'{N}/{k}',f'{d}/{k}') for k in ('include','ops')]; [shutil.copytree(f'{N}/{k}',f'{d}/{k}') for k in ('core','tools','tests')]
    for f,a,b in ch:
        s=open(f'{d}/{f}').read()
        if s.count(a)!=1: return n,False,f'NOT PLANTED, found {s.count(a)} times'
        open(f'{d}/{f}','w').write(s.replace(a,b))
    I=[f'-I{T}/gbuild-ship/generated','-I.','-Iinclude','-Itools','-I/usr/include/libdrm']; failed=False; said=''
    for t in (['test_spec_pass','test_chat_run','test_spec_arms'] if w=='both' else [w] if w!='main' else []):
        c=sh(['g++','-std=c++17','-O1','-fopenmp','-fno-access-control',*I,f'tests/{t}.cpp',*objs,'-o','t','-lpthread','-ldl'],d)
        if c.returncode: return n,False,'DOES NOT COMPILE '+c.stderr[:200]
        r=sh(['./t'],d); failed|=r.returncode!=0; said+=t+': '+next((l for l in r.stdout.split('\n') if l.startswith('FAIL')),'passes')[:150]+' '
    if w in ('both','main'):
        c=sh(['g++','-std=c++17','-O1','-fopenmp',*I,'-c','tools/iq_prefill_decode.cpp','-o','m.o'],d); c=c if c.returncode else sh(['g++','-o','iq','m.o',*objs,'-fopenmp','-lpthread','-ldl'],d)
        if c.returncode: return n,False,'DOES NOT COMPILE '+c.stderr[:200]
        r=sh(['bash',T+'/book_dec3.sh',d+'/iq'],d); failed|=r.returncode!=0; said+='dry runs: '+next((l for l in r.stdout.split('\n') if l.startswith('FAIL')),'pass')[:150]
    shutil.rmtree(d); return n,failed,said
import sys
if sys.argv[1:]: F=[F[0]]+[x for x in F if sys.argv[1] in x[0]]
rc=0
with cf.ThreadPoolExecutor(5) as p:
    for n,f,s in p.map(one,enumerate(F)): ok=f==(n!='none') and 'NOT ' not in s[:9]; rc|=not ok; print('PASS' if ok else 'FAIL',('caught' if f else 'not caught')+':',n,'|',s,flush=True)
print('PLANTED DONE rc=%d'%rc); raise SystemExit(rc)
