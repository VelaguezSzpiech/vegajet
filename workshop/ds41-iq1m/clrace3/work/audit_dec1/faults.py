"""faults.py: faults planted in the merged places of copies of 231dd77c. Every fault runs the lane's own tests of these places, main() faults run dry (iq linked anew). Caught = a test fails that passes for 'none'."""
import subprocess,os,re,shutil,concurrent.futures as cf
T='/srv/dev-bulk/builds/ds41-iq1m-clctx'; D=T+'/dec1b'; Z='/srv/dev-bulk/builds/ds41-iq1m-clrace3'; A=Z+'/audit_dec1'; N=A+'/src'; P='/srv/dev/projects/ds41-iq1m'
S='tools/iq_spec_decode.hpp'; X='tools/iq_prefill_decode.cpp'; R='core/offload/ram_engine.hpp'; L='tests/test_iq_long_chain.cpp'
objs=[f'{D}/obj/{o}' for o in sorted(os.listdir(D+'/obj')) if o.endswith('.o') and 'iq_prefill_decode' not in o and 'iq_tile_prefill' not in o]
F={'none':[],
'same-text check dropped from verify':[(S,'if (ok && !same.put(at,n,next)) {','if (0) {')],
'report: steps==0 asked before the given text':[(S,'    if (r.whole) { // a pass','    if (!r.steps) { std::fprintf(stderr,"MEASURED SPEC %s %s prompt=%zu tokens=0 steps=0: nothing written behind the first word\\n",what,p.name.c_str(),p.ids.size()); return; }\n    if (r.whole) { // a pass')],
'report: given text prints as a real pass':[(S,'    if (r.whole) { // a pass','    if (0) { // a pass')],
'report: empty answer divides by zero':[(S,'    if (!r.steps) { std::fprintf','    if (0) { std::fprintf')],
'swapped() check lost':[(S,'    if (const char* w=flowsw::swapped(a,b)) { err=w; return false; }\n','')],
'new_masks() check lost':[(S,'    if (ArmExtra n;!new_masks(n)) { err="bad VJ_SPEC_NEW_M1 or VJ_SPEC_NEW_M6"; return false; }\n','')],
'M6 unread when M1 is set (pass)':[(S,'for (int i=0;i<2;i++) if (const char* v=std::getenv(names[i]); v && *v)','for (int i=0;i<2;i++) if (const char* v=std::getenv(names[i]); v && *v && !given)')],
'extra switches of the arm not added for M6':[(S,'if (given) { m[0]|=arm_extra().m1; m[1]|=arm_extra().m6; }','if (given) { m[0]|=arm_extra().m1; }')],
'extra switches lost in pass and in its check':[(S,'if (given) { m[0]|=arm_extra().m1; m[1]|=arm_extra().m6; }',''),(S,'    m1|=arm_extra().m1; m6|=arm_extra().m6;\n','')],
'cut not set when the time is over':[(S,'{ r.cut=true; break; }','{ break; }')],
'rows of the windows not logged':[(S,'if (given && keep) given->add(','if (0) given->add(')],
'slot list longer than the slots allowed':[(S,'if (v<RamImage::ordinary || v>have)','if (v<RamImage::ordinary)')],
'compute queues not started':[(X,' && dev.activate_compute_ranks(3,&err);',';')],
'down_toks rule of the test as in staging':[(L,'    else if (!n.rfind("down_toks_", 0)) { const auto a = get<ds41_iq1m_abi::IqDownToksArgs>(p); u.weight(a.ea_f32);','    else if (!n.rfind("down_toks_", 0)) { const auto a = get<ds41_iq1m_abi::IqDownToksArgs>(p);')],
'main: chat booked with 900 MB':[(X,'const size_t reserve=is_chat?spec::kChatReserve : ::reserve;','const size_t reserve=::reserve;')],
'main: everybody booked with 938 MB':[(X,'const size_t reserve=is_chat?spec::kChatReserve : ::reserve;','const size_t reserve=spec::kChatReserve;')],
'main: auto booked like the rest':[(X,'const size_t outside=auto_slots?RamImage::auto_reserve:reserve;','const size_t outside=reserve;')],
'main: all booked with 200 MiB':[(X,'const size_t outside=auto_slots?RamImage::auto_reserve:reserve;','const size_t outside=RamImage::auto_reserve;')],
}
E='VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_DENSE_P8=3'; ST=E.replace(' VJ_IQ_DENSE_P8=3','').replace(' VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1','')+' VJ_IQ_VERIFY_FLOW=1 VJ_CODE_BOTH=1 VJ_FLOW_OPT=0x20005f5b5ffa VJ_ENGRAM_IO_URING=1 VJ_ENGRAM_PIN_SCALES=1 VJ_SPEC_DRAFT=dspark VJ_IQ_PAUSE_SEC=0 VJ_DSPARK_MP_T=1 VJ_IQ_CARD_LIMIT_GIB=31.5 VJ_SPEC_DRAFT_BYTES=2480000000 VJ_SPEC_ARMS=41,41 VJ_SPEC_OPT_M1=ship-row1 VJ_SPEC_OPT_M6=ship-rows'
rest=[f'{D}/list/backend.o',f'{D}/list/rest.a']; cpu=['-DVEGAJET_CPU_ONLY']
TESTS=[('test_spec_arms',cpu,objs,[],''),('test_spec_sametext',cpu,objs,[],''),('test_ram_slots',cpu,objs,[],''),('test_ram_two_sizes',cpu,objs,[],''),('test_chat_run',[],objs,[],''),('test_spec_masks',[],rest,[D+'/mod'],E),('test_iq_long_chain',[],rest,[D+'/mod','stop'],E),('test_spec_start',['-Iinc'],[D+'/obj/ds41_iq1m_kfd_backend.o',D+'/list/rest.a'],[D+'/mod'],ST)]
def sh(c,**k): return subprocess.run(['nice','taskset','-c','0-8,12-20']+c,capture_output=True,text=True,errors='replace',**k)
def env(s): e={k:v for k,v in os.environ.items() if not k.startswith('VJ_')}; e.update(x.split('=',1) for x in s.split()); e['OMP_NUM_THREADS']='1'; e['TMPDIR']=Z+'/tmp'; return e
I=[f'-I{T}/gbuild-ship/generated','-I.','-Iinclude','-Itools','-I/usr/include/libdrm']
def one(x):
    i,(n,ch)=x; d=f'{A}/f{i}'; shutil.rmtree(d,ignore_errors=True); os.makedirs(d+'/inc'); [os.symlink(f'{N}/{k}',f'{d}/{k}') for k in ('core','include','ops')]; [shutil.copytree(f'{N}/{k}',f'{d}/{k}') for k in ('tools','tests')]
    for f,a,b in ch:
        s=open(f'{d}/{f}').read()
        if s.count(a)!=1: return n,{'PLANT':f'count {s.count(a)}'}
        open(f'{d}/{f}','w').write(s.replace(a,b))
    out={}; main=n.startswith('main') or n=='none'
    for t,fl,o,arg,ev in TESTS:
        if t=='test_spec_start':
            c=sh(['bash','tests/spec_start_cut.sh','.','inc'],cwd=d)
            if c.returncode: out[t]='cut refuses'; continue
        c=sh(['g++','-std=c++17','-O1','-fopenmp','-fno-access-control',*fl,*I,f'tests/{t}.cpp',*o,'-o',d+'/t','-lpthread','-ldl'],cwd=d,env=env(''))
        if c.returncode: out[t]='COMPILE '+' '.join(re.findall(r'(?:error|undefined).*',c.stderr)[:1])[:120]; continue
        try: r=sh(['setarch','-R',d+'/t',*arg],cwd=d,env=env(ev or 'A=1'),timeout=600); g=[l for l in (r.stdout+r.stderr).split('\n') if re.search(r'FAIL|refused|FATAL',l)]; out[t]=f'rc={r.returncode} '+(g[0][:130] if r.returncode and g else '')
        except subprocess.TimeoutExpired: out[t]='timeout'
        os.remove(d+'/t')
    if main:
        c=sh(['g++','-std=c++17','-O1','-fopenmp',*I,'-c','tools/iq_prefill_decode.cpp','-o',d+'/m.o'],cwd=d,env=env('')); c2=sh(['g++','-o',d+'/iq',d+'/m.o',*objs,'-fopenmp','-lpthread','-ldl'],cwd=d) if not c.returncode else c
        if c2.returncode: out['iq']='COMPILE'
        else:
            g={}; s=open(P+'/clrace3/work/audit_dec1/dry.py').read(); exec(s[:s.index('C=[(')].replace("D+'/iq'","IQ"),g); g['IQ']=d+'/iq'; B={'VJ_SPEC_OPT_M1':'ship-row1','VJ_SPEC_OPT_M6':'ship-rows'}
            for k,c in {'chat':('chat','c',{}),'spec':('spec','s',B),'auto188':('spec','a',{**B,'VJ_IQ_CACHE_SLOTS':'auto','VJ_IQ_CACHE_SPLIT':'64:2498560','VJ_SPEC_SLOTS':'36,188'})}.items():
                q=g['run'](c); out['dry '+k]=re.search(r'rc=\S+',q)[0]+' '+' '.join(re.findall(r'auto slots: \d+|refused.*',q))[:120]
    shutil.rmtree(d); return n,out
with cf.ThreadPoolExecutor(6) as x:
    base=None
    for n,o in x.map(one,enumerate(F.items())):
        if n=='none': base=o; print('none:',o,flush=True); continue
        bad={t:v for t,v in o.items() if v.split(' ')[0]!=base.get(t,'').split(' ')[0] or (t.startswith('dry') and v!=base.get(t))}; print(('CAUGHT ' if bad else 'MISSED ')+n,bad,flush=True)
print('FAULTSDONE')
