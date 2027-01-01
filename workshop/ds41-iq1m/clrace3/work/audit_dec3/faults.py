"""faults.py: my seven missed faults again and new ones, in copies of ed3ee580; the lane's tests of these places and its dry runs (copy of book_dec3.sh). Small folder, deleted per case."""
import subprocess,os,re,shutil,concurrent.futures as cf
T='/srv/dev-bulk/builds/ds41-iq1m-clctx'; D=T+'/dec3b'; Z='/srv/dev-bulk/builds/ds41-iq1m-clrace3'; A=Z+'/audit_dec3'; N=A+'/src'; W='/srv/dev/projects/ds41-iq1m/clrace3/work/audit_dec3'
S='tools/iq_spec_decode.hpp'; X='tools/iq_prefill_decode.cpp'; H='tools/iq_chat_run.hpp'; Q='core/ds41_iq1m_switch_needs.hpp'
objs=[f'{D}/obj/{o}' for o in sorted(os.listdir(D+'/obj')) if o.endswith('.o') and 'iq_prefill_decode' not in o and 'iq_tile_prefill' not in o]
zero='if (!r.steps) { std::fprintf(stderr,"MEASURED SPEC %s %s prompt=%zu tokens=0 steps=0: nothing written behind the first word\\n",what,p.name.c_str(),p.ids.size()); return; }'
pick='if (t.empty()) m[i]=i?flowsw::kShipRows:flowsw::kShipRow1; else if (t=="staging") m[i]=i?flowsw::kStagingRows:flowsw::kStagingRow1;'
call='const size_t outside=spec::beside_experts(is_chat,is_spec,'
F={'none':[],
'old 1 same-text check removed':[(S,'if (ok && !same.put(at,n,next)) {','if (0) {')],
'old 2 report asks steps first':[(S,'    if (r.whole) { // a pass','    '+zero+'\n    if (r.whole) { // a pass')],
'old 3 given text as a real pass':[(S,'    if (r.whole) { // a pass','    if (0) { // a pass')],
'old 4 extra switches lost, M6':[(S,'t.opt_m6=m[1]|arm_extra().m6;','t.opt_m6=m[1];')],
'old 5 extra switches lost, pass and check':[(S,'t.opt_m1=m[0]|arm_extra().m1; t.opt_m6=m[1]|arm_extra().m6;','t.opt_m1=m[0]; t.opt_m6=m[1];'),(S,'    m1|=arm_extra().m1; m6|=arm_extra().m6;\n','')],
'old 6 main: all 938 MB':[(X,call,'const size_t outside=!auto_slots?spec::kChatReserve:spec::beside_experts(is_chat,is_spec,')],
'old 7 main: all 200 MiB':[(X,call,'const size_t outside=!auto_slots?RamImage::auto_reserve:spec::beside_experts(is_chat,is_spec,')],
'new 1 default for rows is the old set':[(S,pick,pick.replace('i?flowsw::kShipRows:','i?flowsw::kStagingRows:'))],
'new 2 unset M6 follows VJ_FLOW_OPT when M1 is named':[(S,'if (t.empty()) m[i]=i?flowsw::kShipRows:','if (t.empty()) m[i]=i && std::getenv(names[0]) && *std::getenv(names[0])?flowsw::mask():i?flowsw::kShipRows:')],
'new 3 card memory for arguments not asked for':[(Q,'{kKaVram, std::strcmp(env("VJ_FLOW_KA_VRAM"), "1") != 0','{kKaVram, false && std::strcmp(env("VJ_FLOW_KA_VRAM"), "1") != 0')],
'new 4 staging gives the one-row set to all':[(S,'m[i]=i?flowsw::kStagingRows:flowsw::kStagingRow1;','m[i]=flowsw::kStagingRow1;')],
'new 5 six rows with csarows everywhere':[(S,'return rows==6u && pos<kCsaRowsSixFrom ?','return 0 ?')],
'new 6 printed line shows the one-row set twice':[(S,'"+flowsw::text(i?m6:m1)+"\\n"','"+flowsw::text(m1)+"\\n"'),(S,'(unsigned long long)(i?m6:m1)','(unsigned long long)m1')],
'new 7 main: kernels of the default not looked for':[(X,'wanted|=m1|m6; std::fputs','std::fputs')],
'new 8 step does not take the switches of the pass':[(S,'if (has_width_opt) flowsw::mask() = step_switches(','if (0) flowsw::mask() = step_switches(')],
'dec3 1 repeat() with the matrices of the last arm':[(S,'    if (dense_r64::swaps() && !session.dense_form((m1&m6&flowsw::kDenseP8)!=0u,err)) return false; //','    //')],
'dec3 2 idxscan without the split accepted':[(Q,'{kIdxScan, kLongChain | kIdxSplit20 | kIdxSplitLow}','{kIdxScan, kLongChain}')],
'dec3 3 planar: only gudeal asked':[(Q,'{kGuRow1Iq1s | kGuHybrid | kGuRows | kGuDeal | kDownRows | kDownToks | kDownTyped | kFlatRouted, *env("VJ_IQ_PLANAR")','{kGuDeal, *env("VJ_IQ_PLANAR")')],
'dec3 4 staging not checked against the environment':[(S,'for (const auto x:m) if (const std::string w=flowsw::blocked(x);','for (const auto x:m) if (const std::string w=(x==flowsw::kStagingRow1 || x==flowsw::kStagingRows)?std::string():flowsw::blocked(x);')],
'dec3 5 main: arms from 100 on, only the first set looked at':[(X,'for (const auto m:{m1|x.m1,m6|x.m6})','for (const auto m:{m1|x.m1})')],
'dec3 6 main: refusal is only a warning':[(X,'if (!spec::spec_masks(m1,m6,why)) { std::fprintf(stderr,"refused before KFD: %s\\n",why.c_str()); return 2; }','if (!spec::spec_masks(m1,m6,why)) { std::fprintf(stderr,"refused before KFD: %s\\n",why.c_str()); }')],
}
E='VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 VJ_IQ_M25_FAST=1 VJ_IQ_EXPERT_ORDER=1 VJ_IQ_DENSE_P8=3'
rest=[f'{D}/list/backend.o',f'{D}/list/rest.a']
TESTS=[('test_spec_arms',['-DVEGAJET_CPU_ONLY'],objs,[],''),('test_spec_pass',[],objs,[],''),('test_chat_run',[],objs,[],''),('test_spec_masks',[],rest,[D+'/mod'],E),('test_chat_masks',[],rest,[D+'/mod'],E.replace('=3','=0')+' VJ_CODE_BOTH=1 VJ_FLOW_OPT=0x20005f5b5ffa')]
def sh(c,**k): return subprocess.run(['nice','taskset','-c','0-8,12-20']+c,capture_output=True,text=True,errors='replace',**k)
def env(s=''): e={k:v for k,v in os.environ.items() if not k.startswith('VJ_')}; e.update(x.split('=',1) for x in s.split()); e.update(OMP_NUM_THREADS='1',TMPDIR=Z+'/tmp'); return e
I=[f'-I{T}/gbuild-ship/generated','-I.','-Iinclude','-Itools','-I/usr/include/libdrm']
MISS=A+'/miss'
if not os.path.isdir(MISS): os.makedirs(MISS); [os.symlink(f'{D}/mod/{f}',f'{MISS}/{f}') for f in os.listdir(D+'/mod') if 'gu_deal' not in f]
def one(x):
    i,(n,ch)=x; d=f'{A}/g{i}'; shutil.rmtree(d,ignore_errors=True); os.makedirs(d); [os.symlink(f'{N}/{k}',f'{d}/{k}') for k in ('include','ops')]; [shutil.copytree(f'{N}/{k}',f'{d}/{k}') for k in ('tools','tests','core')]
    for f,a,b in ch:
        s=open(f'{d}/{f}').read()
        if s.count(a)!=1: shutil.rmtree(d); return n,{'PLANT':f'count {s.count(a)}: {a[:50]}'}
        open(f'{d}/{f}','w').write(s.replace(a,b))
    out={}
    for t,fl,o,arg,ev in TESTS:
        c=sh(['g++','-std=c++17','-O1','-fopenmp','-fno-access-control',*fl,*I,f'tests/{t}.cpp',*o,'-o','t','-lpthread','-ldl'],cwd=d,env=env())
        if c.returncode: out[t]='COMPILE '+' '.join(re.findall(r'(?:error|undefined).*',c.stderr)[:1])[:120]; continue
        try: r=sh(['setarch','-R',d+'/t',*arg],cwd=d,env=env(ev or 'A=1'),timeout=1500); g=[l for l in (r.stdout+r.stderr).split('\n') if re.search(r'^FAIL|Assert|FATAL|RECORDER',l)]; out[t]=f'rc={r.returncode} '+(g[0][-130:] if r.returncode and g else '')
        except subprocess.TimeoutExpired: out[t]='timeout'
    if 'main' in n or n=='none' or 'dec3' in n or 'new' in n:
        c=sh(['g++','-std=c++17','-O1','-fopenmp',*I,'-c','tools/iq_prefill_decode.cpp','-o','m.o'],cwd=d,env=env()); c=c if c.returncode else sh(['g++','-o','iq','m.o',*objs,'-fopenmp','-lpthread','-ldl'],cwd=d)
        if c.returncode: out['iq']='COMPILE'
        else:
            r=sh(['bash',W+'/book.sh',d+'/iq'],cwd=d,env=env()); out['book']=f'rc={r.returncode} '+next((l for l in r.stdout.split('\n') if l.startswith('FAIL')),'')[:120]
            g={}; s=open(W+'/dry.py').read(); exec(s[:s.index('C=[]')].replace("D+'/iq'","IQ").replace("D+'/mod'","MODS"),g); g['IQ']=d+'/iq'; g['MODS']=MISS; q=g['run'](('spec','a kernel missing',{})); out['missing kernel']=re.search(r'rc=\S+',q)[0]
    shutil.rmtree(d); return n,out
with cf.ThreadPoolExecutor(6) as x:
    base=None
    for n,o in x.map(one,enumerate(F.items())):
        if n=='none': base=o; print('none:',o,flush=True); continue
        bad={t:v for t,v in o.items() if v.split(' ')[0]!=base.get(t,'').split(' ')[0]}; print(('CAUGHT ' if bad else 'MISSED ')+n,bad,flush=True)
print('FAULTSDONE')
