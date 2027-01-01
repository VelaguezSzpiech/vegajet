"""plant_dec2.py: the faults that the audit of 231dd77c could plant without a test noticing, each once in a copy of dec2. Caught = the named test or the dry runs of book_dec2.sh fail; 'none' must pass."""
import subprocess,os,shutil,concurrent.futures as cf
T='/srv/dev-bulk/builds/ds41-iq1m-clctx'; D=T+'/dec2b'; N=T+'/dec2'; S='tools/iq_spec_decode.hpp'; X='tools/iq_prefill_decode.cpp'; H='tools/iq_chat_run.hpp'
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
('main(): everything booked with 200 MiB','main',[(X,call,'const size_t outside=!auto_slots?RamImage::auto_reserve:spec::beside_experts(is_chat,is_spec,')])]
e={k:v for k,v in os.environ.items() if not k.startswith('VJ_')}; e.update(OMP_NUM_THREADS='1',TMPDIR=T+'/tmp')
def sh(c,d): return subprocess.run(c,cwd=d,env=e,capture_output=True,text=True,errors='replace',timeout=900)
def one(x):
    i,(n,w,ch)=x; d=f'{T}/tmp/plant{i}'; shutil.rmtree(d,ignore_errors=True); os.makedirs(d); [os.symlink(f'{N}/{k}',f'{d}/{k}') for k in ('core','include','ops')]; [shutil.copytree(f'{N}/{k}',f'{d}/{k}') for k in ('tools','tests')]
    for f,a,b in ch:
        s=open(f'{d}/{f}').read()
        if s.count(a)!=1: return n,False,f'NOT PLANTED, found {s.count(a)} times'
        open(f'{d}/{f}','w').write(s.replace(a,b))
    I=[f'-I{T}/gbuild-ship/generated','-I.','-Iinclude','-Itools','-I/usr/include/libdrm']; failed=False; said=''
    for t in (['test_spec_pass','test_chat_run'] if w=='both' else [w] if w!='main' else []):
        c=sh(['g++','-std=c++17','-O1','-fopenmp','-fno-access-control',*I,f'tests/{t}.cpp',*objs,'-o','t','-lpthread','-ldl'],d)
        if c.returncode: return n,False,'DOES NOT COMPILE '+c.stderr[:200]
        r=sh(['./t'],d); failed|=r.returncode!=0; said+=t+': '+next((l for l in r.stdout.split('\n') if l.startswith('FAIL')),'passes')[:150]+' '
    if w in ('both','main'):
        c=sh(['g++','-std=c++17','-O1','-fopenmp',*I,'-c','tools/iq_prefill_decode.cpp','-o','m.o'],d); c=c if c.returncode else sh(['g++','-o','iq','m.o',*objs,'-fopenmp','-lpthread','-ldl'],d)
        if c.returncode: return n,False,'DOES NOT COMPILE '+c.stderr[:200]
        r=sh(['bash',T+'/book_dec2.sh',d+'/iq'],d); failed|=r.returncode!=0; said+='dry runs: '+next((l for l in r.stdout.split('\n') if l.startswith('FAIL')),'pass')[:150]
    shutil.rmtree(d); return n,failed,said
rc=0
with cf.ThreadPoolExecutor(5) as p:
    for n,f,s in p.map(one,enumerate(F)): ok=f==(n!='none') and 'NOT ' not in s[:9]; rc|=not ok; print('PASS' if ok else 'FAIL',('caught' if f else 'not caught')+':',n,'|',s,flush=True)
print('PLANTED DONE rc=%d'%rc); raise SystemExit(rc)
