"""chat4_faults.py: faults planted in copies of tools/ of 279db52d; clctx's test_chat_run and my own version with two chats in one program must fail."""
import os,subprocess,shutil,re,concurrent.futures as cf
A='/srv/dev-bulk/builds/ds41-iq1m-clrace3/audit_chat4'; T='/srv/dev-bulk/builds/ds41-iq1m-clctx'; N=A+'/new'
C='tools/iq_chat_run.hpp'; S='tools/iq_spec_decode.hpp'
objs=[f'{T}/chat4/obj/{o}' for o in sorted(os.listdir(T+'/chat4/obj')) if o.endswith('.o') and 'iq_prefill_decode' not in o and 'iq_tile_prefill' not in o]
F={'none':[],
'undone draft kept':[(S,'if (!Base::finish(keep)) return false;','if (!Base::finish(keep+(keep && keep<last_rows))) return false;')],
'tile limit 16,384 off by one':[(C,'chat.six || text.size()>TileLayout::key_rows','chat.six || text.size()>=TileLayout::key_rows')],
'tile limit 16,385 allowed':[(C,'chat.six || text.size()>TileLayout::key_rows','chat.six || text.size()>TileLayout::key_rows+1')],
'draft rows of later message shifted by one':[(C,'const auto t1=Clock::now(); if (!target.extend','const auto t1=Clock::now(); if (from) std::rotate(tail.rows.begin(),tail.rows.begin()+1,tail.rows.end()); if (!target.extend')],
'Engram word off by one at message start':[(C,'const bool ok=rows.row(layer,all,pos,token,v,why); wait','const bool ok=rows.row(layer,all,pos==from && from?pos-1:pos,token,v,why); wait')],
'engine not reset':[(S,'    e.reset_sequence();\n    {','    {')],
'draft windows not reset':[(S,'    target->reset_history(); //','    //')],
'end of a cut answer not added':[(C,'if (k && text.back()!=int32_t(kEndOfAnswer)) text.push_back(kEndOfAnswer);','')],
'last draft commit not waited for':[(C,'if (!flush_drafter_commit(target.drafter(),err,0)) return false;','')],
'Engram reader of the message left in place':[(C,'    e.set_engram_provider([&rows,tp=&target]','    if (0) e.set_engram_provider([&rows,tp=&target]')],
'last answer word lost':[(C,'text.insert(text.end(),r.ids.begin(),r.ids.end());','text.insert(text.end(),r.ids.begin(),r.ids.end()-(r.ids.size()>1));')],
'no clock inside tiles':[(C,'if (l==1 && until!=INFINITY && program_seconds()>until)','if (0)')],
'no clock inside an answer':[(S,'if (until!=INFINITY && program_seconds()>=until) { r.cut=true; break; }','')],
'next message begun after a late one':[(C,'text.size()-from,err.c_str()); err.clear(); whole=false; over=true; break; }','text.size()-from,err.c_str()); err.clear(); whole=false; continue; }')],
'masks of one and more rows exchanged':[(S,'t.opt_m1=m[0]; t.opt_m6=m[1];','t.opt_m1=m[1]; t.opt_m6=m[0];')],
'pinned scales not put back':[(C,'m6::M6FfnStep::m25_fast()=m25; rows.set_use_pinned_scales(pin); }','m6::M6FfnStep::m25_fast()=m25; }')],
'always normal math':[(C,'if (!(six?read_six(*target,text,next,in,err,false,6u,end-3):read_tiles(step,e,b,session,rows,*target,text,math,','if (!(six?read_six(*target,text,next,in,err,false,6u,end-3):read_tiles(step,e,b,session,rows,*target,text,prompt_math::Choice::plain,')],
'second chat: text of the first kept':[(C,'    for (size_t ci=0;ci<plan.chats.size() && !over;ci++) {','    std::vector<int32_t> text; for (size_t ci=0;ci<plan.chats.size() && !over;ci++) {'),(C,'if (!target) return false; std::vector<int32_t> text; std::vector<float> last','if (!target) return false; std::vector<float> last')],
'second chat: state of the first kept':[(C,'    for (size_t ci=0;ci<plan.chats.size() && !over;ci++) {','    Run i0; auto target=fresh(i0); if (!target) return false; for (size_t ci=0;ci<plan.chats.size() && !over;ci++) {'),(C,'Run info; auto target=fresh(info); if (!target) return false; std::vector<int32_t> text;','Run info=i0; std::vector<int32_t> text;')],
}
def own(t): # two chats in one program: messages before `split` in the first, the others in the second
    def r(a,b):
        nonlocal t; assert t.count(a)==1,(t.count(a),a); t=t.replace(a,b)
    r('static int32_t word(','static unsigned split=2;\nstatic int32_t word('); r('names+=(m?",m":"m")','names+=(!m?"m":m==split?";m":",m")')
    r('if (m && text.back()!=1) text.push_back(1);','if (m==split) text.clear(); if (m && m!=split && text.back()!=1) text.push_back(1);')
    a=t.index('    fresh(); Out o=talk('); b=t.index('    for (const char* f:{"/pack/pack.idx","/pack/pack.json","/pack/pack-0000.vjdata","/pack"')
    body='''    int heat2=0; (void)heat2; (void)line; { fresh(); Out o=talk({300,20,250,30,5},40,"tile",false,true); want(o.ok && o.answers.size()==5,"two chats, tiles, windows",o.err); line("two chats in tiles",o); }
    { fresh(); Out o=talk({300,20,7,30},40,"tile"); want(o.ok && o.answers.size()==4,"short second chat",o.err); line("short second chat",o); }
    { fresh(); Out o=talk({300,20,250,30},40,"six,tile"); want(o.ok && o.answers.size()==4,"six then tiles",o.err); line("first chat six words a step, second in tiles",o); }
    { fresh(); Out o=talk({300,20,250,30},40,"tile,six"); want(o.ok && o.answers.size()==4,"tiles then six",o.err); line("first chat in tiles, second six words a step",o); }
    { fresh(); w.script[300]=1; Out o=talk({300,20,1,30},40,"tile"); want(o.ok && o.answers.size()==4,"empty answer, then a chat of one word",o.err); line("empty first answer, second chat of one word",o); }
'''
    return t[:a]+body+t[b:]
def one(x):
    i,(n,ch)=x; d=f'{A}/f{i}'; shutil.rmtree(d,ignore_errors=True); os.makedirs(d); 
    for k in ('core','include','ops'): os.symlink(f'{N}/{k}',f'{d}/{k}')
    shutil.copytree(N+'/tools',d+'/tools'); shutil.copytree(N+'/tests',d+'/tests')
    for f,a,b in ch:
        s=open(f'{d}/{f}').read()
        if s.count(a)!=1: return n,f'PLANT count {s.count(a)}: {a[:60]}'
        open(f'{d}/{f}','w').write(s.replace(a,b))
    open(d+'/tests/own_chats.cpp','w').write(own(open(d+'/tests/test_chat_run.cpp').read())); out=[]
    for t in ('test_chat_run','own_chats'):
        c=subprocess.run(['nice','g++','-std=c++17','-O1','-fopenmp','-DVEGAJET_CPU_ONLY','-fno-access-control',f'-I{T}/gbuild-ship/generated','-I.','-Iinclude','-Itools','-I/usr/include/libdrm',f'tests/{t}.cpp',*objs,'-o',f'{d}/{t}','-lpthread','-ldl'],cwd=d,capture_output=True,text=True)
        if c.returncode: out.append(t+' COMPILE '+' '.join(re.findall(r'error.*',c.stderr)[:1])); continue
        try: r=subprocess.run(['nice',f'{d}/{t}'],capture_output=True,text=True,errors='replace',timeout=400,env=dict(os.environ,OMP_NUM_THREADS='1')); rc=r.returncode; fl=[l for l in r.stdout.split('\n') if l.startswith('FAIL ')]; open(f'{d}/{t}.log','w').write(r.stdout+r.stderr)
        except subprocess.TimeoutExpired: rc='timeout'; fl=[]
        out.append(f'{t} rc={rc} {len(fl)} FAIL'+(f' first: {fl[0][5:120]}' if fl else ''))
    return n,' | '.join(out)
with cf.ThreadPoolExecutor(8) as x:
    for n,r in x.map(one,enumerate(F.items())): print(f'{n:44s} {r}',flush=True)
