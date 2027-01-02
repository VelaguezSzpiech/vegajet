import re
S='/srv/dev/projects/ds41-iq1m/clprefill/work/stg/'
def sub(f,prs):
    t=open(S+f).read()
    for a,b in prs:
        assert t.count(a)==1,(f,t.count(a),a[:70]); t=t.replace(a,b)
    open(S+f,'w').write(t)
t=open(S+'core/ds41_iq1m_tile.hpp').read()
m=re.search(r'        static const char\* const mods\[\]=(\{.*?\});\n',t); lst=m[1]
open(S+'core/ds41_iq1m_tile_modules.hpp','w').write('''// SPDX-License-Identifier: AGPL-3.0-only
// The modules of the tile and what must be inside them. One check for the cards (Tile::open), the dry run and the bounds test:
// a module built with the wrong flags holds another kernel, loads without complaint and is only missed at its first launch.
#pragma once
#include "core/grid_planner.hpp"
#include <algorithm>
#include <string>
#include <vector>

namespace vegajet::ds41_iq1m {
inline const std::vector<std::string>& tile_modules() {
    static const std::vector<std::string> all=[] {
        std::vector<std::string> v'''+lst+''';
        for (const char* t:{"gu_q1_0","gu_iq1s","gu_iq2xs","dn_q1_0","dn_iq1s","dn_iq1m","dn_iq2xs","dn_iq2xxs"}) for (const char* k:{"_k16","_k8","_k4","_k2","_k1"}) v.push_back(std::string(t)+k);
        return v; }();
    return all;
}
// Every module can be read, passes the scratch gate of the loader and holds a kernel of its own name (ops, hc and side are collections).
inline bool tile_modules_ok(const std::string& dir,std::string* err) {
    std::string bad; unsigned n=0;
    for (const auto& m:tile_modules()) {
        const std::string name="vj_ds41_tile_"+m; const auto co=planner::parse_code_object_file(dir+"/"+name+".hsaco"); std::string why;
        if (!co.ok) why=co.error; else if (co.kernels.empty()) why="no kernel"; else if (!planner::validate_no_scratch(co,&why)) {}
        else if (m!="ops" && m!="hc" && m!="side" && !co.find(name)) why="holds "+co.kernels[0].name+" instead of its own kernel";
        if (!why.empty()) { ++n; bad+=(bad.empty()?"":"; ")+name+": "+why; }
    }
    if (n && err) *err="tile: "+std::to_string(n)+" of "+std::to_string(tile_modules().size())+" modules are wrong: "+bad;
    return !n;
}
}
''')
t=t.replace(m[0],'        if (!tile_modules_ok(dir,err)) return false;\n')
a='''            for (auto* n:mods) if (!b.dev_.load_hsaco(r,dir+"/vj_ds41_tile_"+n+".hsaco",err)) return false;
'''; assert a in t
i=t.index(a); j=t.index('            if (!b.kernel(r,"vj_ds41_idx_select")',i)
t=t[:i]+a.replace('auto* n:mods','const auto& n:tile_modules()')+t[j:]
t=t.replace('#include "core/ds41_iq1m_prefill_engine.hpp"\n','#include "core/ds41_iq1m_prefill_engine.hpp"\n#include "core/ds41_iq1m_tile_modules.hpp"\n',1)
a='''        auto* k=b.kernel(r,name); ++launches;
        if (side_to) { if (k && !b.dev_.drain_requested() && side(b,r,*k,gx,gy,gz,lanes,&a,sizeof(a),wait)) return true; if (why.empty()) why="launch "+name; return false; }
        if (k && !b.dev_.drain_requested() && b.dev_'''
assert t.count(a)==1
t=t.replace(a,'''        auto* k=b.kernel(r,name); ++launches;
        const auto refused=[&](const char* reason) {
            if (!why.empty()) why+="; ";
            why+="launch "+name+" on card "+std::to_string(r)+" refused: "+reason+" (grid "+std::to_string(gx)+"x"+std::to_string(gy)+"x"+std::to_string(gz)+" groups of "+std::to_string(lanes)+", "+std::to_string(sizeof(a))+" argument bytes"+(k?", kernel wants "+std::to_string(k->kernarg_size)+" bytes and at most "+std::to_string(k->max_flat_workgroup_size)+" per group":std::string())+")"; return false; };
        if (!k) return refused("no loaded module holds a kernel of this name");
        if (b.dev_.drain_requested()) return refused("a stop was requested");
        if (side_to) return side(b,r,*k,gx,gy,gz,lanes,&a,sizeof(a),wait) || refused("the second queue did not take it");
        if (b.dev_''')
a='''        if (why.empty()) why="launch "+name; return false;
    }
    template<class B> bool submit_only'''
assert t.count(a)==1
t=t.replace(a,'''        return refused("the runtime did not take it, or it did not end (address, grid, argument slots: see the line of vegajet::kfd above)");
    }
    template<class B> bool submit_only''')
open(S+'core/ds41_iq1m_tile.hpp','w').write(t)

sub('tools/iq_tile_prefill.cpp',[
('        if (permit!=CardPermission::open) { std::puts("DRY PASS arguments, placement and memory; ended before the cards"); return 0; }',
'''        if (std::strcmp(argv[3],"dry") && !tile_modules_ok(argv[3],&err)) { std::fprintf(stderr,"refused before KFD: %s\\n",err.c_str()); return 1; }
        if (permit!=CardPermission::open) { std::puts(std::strcmp(argv[3],"dry")?"DRY PASS arguments, placement, memory and tile modules; ended before the cards":"DRY PASS arguments, placement and memory; modules NOT checked; ended before the cards"); return 0; }'''),
('    const bool paired=std::getenv("VJ_IQ_TILE_AB")',
'''    // VJ_IQ_TIMED=K with VJ_IQ_CED: the first K arms are timed when the first text comes a second time, so that all quality results are out before.
    const unsigned timed_arms=std::getenv("VJ_IQ_TIMED")?std::atoi(std::getenv("VJ_IQ_TIMED")):0;
    if (timed_arms && (texts.size()<2 || texts.back().name!=texts[0].name || texts.back().ids!=texts[0].ids || reps<2 || ns.size()!=1)) { std::fprintf(stderr,"VJ_IQ_TIMED needs the first text again as the last one, one N and at least 2 rounds\\n"); return 2; }
    const bool paired=std::getenv("VJ_IQ_TILE_AB")'''),
('const bool timed=&text==&texts[0] && n==','const bool late=timed_arms && &text==&texts.back(),timed=&text==&texts[0] && n=='),
('for (unsigned round=0;round<=(timed?reps:0) && ok;round++) for (unsigned j=0;j<ced.size() && ok;j++) {\n                        const unsigned arm=round&1?ced.size()-1-j:j,',
 'const unsigned many=late?timed_arms:ced.size(); for (unsigned round=late;round<=(late || (timed && !timed_arms)?reps:0) && ok;round++) for (unsigned j=0;j<many && ok;j++) {\n                        const unsigned arm=round&1?many-1-j:j,'),
('(ced[arm].first && &text!=&texts[0])) continue;','(ced[arm].first && !late && &text!=&texts[0])) continue;'),
('                        const Seen* same=nullptr;','''                        if (timed_arms && &text==&texts[0]) quality[arm]={out.begin(),out.begin()+vocab};
                        if (late) { if (quality[arm].size()!=vocab || std::memcmp(quality[arm].data(),out.data(),size_t(vocab)*4)) { err="timed arm "+std::to_string(arm)+" differs from its own quality round"; ok=false; break; } continue; }
                        const Seen* same=nullptr;'''),
('if (ok && timed && reps) for (unsigned arm','if (ok && (late || (timed && !timed_arms)) && reps) for (unsigned arm'),
('            unsigned wanted=refs;\n','            unsigned wanted=refs; std::map<unsigned,std::vector<float>> quality; // last logits of every arm in its quality round\n'),
('!good || ced.size()<2','!good || ced.size()<2 || timed_arms>ced.size()'),
])

sub('tests/test_iq_tile_bounds.cpp',[
('    bool load_hsaco(unsigned,const std::string&,std::string*) { return true; }',
'''    // The real modules: names, argument sizes and group limits as the loader of the runtime sees them.
    std::map<std::string,planner::KernelMeta> held; std::set<std::string> read; uint64_t shapes=0;
    bool load_hsaco(unsigned,const std::string& f,std::string* err) { if (!read.insert(f).second) return true; const auto co=planner::parse_code_object_file(f); if (!co.ok || co.kernels.empty()) { if (err) *err=f+": "+co.error; return false; } for (const auto& x:co.kernels) held[x.name]=x; return true; }
    bool shape(const Kernel& kn,unsigned gx,unsigned gy,unsigned gz,unsigned lanes,size_t bytes) {
        ++shapes; const auto& x=held.at(kn.name); const size_t own=(bytes+7)/8*8; const auto g=preflight_guards::check_workitem_grid(gx,gy,gz,lanes,1,1);
        if (g.ok && lanes==x.max_flat_workgroup_size && (x.kernarg_segment_size==bytes || x.kernarg_segment_size==own || x.kernarg_segment_size==own+256) && x.group_segment_fixed_size<=65536 && !x.private_segment_fixed_size) return true;
        std::fprintf(stderr,"SHAPE kernel %s: %u lanes and %zu argument bytes given, module says %u lanes, %u bytes, %u bytes of group memory, %u scratch %s\\n",kn.name.c_str(),lanes,bytes,x.max_flat_workgroup_size,x.kernarg_segment_size,x.group_segment_fixed_size,x.private_segment_fixed_size,g.why.c_str()); return good=false; }'''),
('const void* args,size_t bytes,bool barrier) {\n','const void* args,size_t bytes,bool barrier) {\n        if (!shape(kn,gx,gy,gz,bx,bytes)) return false;\n'),
('const void* args,size_t bytes,bool wait,bool,kfd::AqlDispatchPacket& p) {\n','const void* args,size_t bytes,bool wait,bool,kfd::AqlDispatchPacket& p) {\n        if (!shape(kn,gx,gy,gz,bx,bytes)) return false;\n'),
('{ auto& x=k[n]; x.name=n; return &x; }','{ const auto h=dev_.held.find(n); if (h==dev_.held.end()) return nullptr; auto& x=k[n]; x.name=n; x.kernarg_size=h->second.kernarg_segment_size; x.max_flat_workgroup_size=h->second.max_flat_workgroup_size; return &x; }'),
('int main() {\n','''int main(int argc,char** argv) {
    if (argc!=2) { std::fprintf(stderr,"usage: test_iq_tile_bounds MODULES (the folder the run on the cards will load)\\n"); return 2; }
    const std::string mods=argv[1]; if (std::string why; !std::getenv("VJ_SKIP_MODULES") && !tile_modules_ok(mods,&why)) { std::printf("FAIL modules: %s\\n",why.c_str()); return 1; }
'''),
('        Backend b; Session s;','''        Backend b; { std::string why; for (const auto& f:std::filesystem::directory_iterator(mods)) if (f.path().extension()==".hsaco" && f.path().filename().string().rfind("vj_ds41_tile_",0) && !b.dev_.load_hsaco(0,f.path().string(),&why)) { std::printf("FAIL %s\\n",why.c_str()); return 1; } } // the backend's own modules; those of the tile are loaded by open()
        Session s;'''),
('t.open(b,s,"x",cap,&err)','t.open(b,s,mods,cap,&err)'),
('        auto& card=t.card;\n','''        auto& card=t.card;
        {   // a launch without its kernel must be refused with the reason
            vegajet::ds41_iq1m_tile::OpArgs none{}; const bool took=card.launch(b,1,"vj_ds41_tile_not_there",1,1,1,64,none); if (took || card.why.find("no loaded module holds")==std::string::npos) { std::printf("FAIL refusal has no reason: %s\\n",card.why.c_str()); return 1; } card.why.clear(); card.launches=0;
        }
'''),
])
t=open(S+'tests/test_iq_tile_bounds.cpp').read()
if '#include <filesystem>' not in t: t=t.replace('#include <cstdio>\n','#include <cstdio>\n#include <filesystem>\n',1)
open(S+'tests/test_iq_tile_bounds.cpp','w').write(t)
p='/srv/dev/projects/ds41-iq1m/clprefill/work/buildmod_stg.py'; t=open(p).read()
a="r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)'"; assert a in t
t=t.replace(a,"r'\\bFLAGS\\b(.*?)(?:\\bWHEN_EXISTS\\b|\\bLANE\\b|$)'") # -DVJ_TD_PLANES holds the letters LANE
a="bad=[(n,s) for n,s in r if s!='ok']\n"; assert a in t
t=t.replace(a,a+'''seen={}
for n,_ in sel: # two modules from different flags must not be the same bytes
    f=D+'/'+n+'.hsaco'
    if os.path.exists(f): seen.setdefault(hashlib.sha256(open(f,'rb').read()).hexdigest(),[]).append(n)
bad+=[(v[0],'SAME BYTES as '+' '.join(v[1:])) for v in seen.values() if len(v)>1]
''')
open(p,'w').write(t)
for a,b in (('b43.sh','b44.sh'),('bounds43.sh','bounds44.sh'),('order43.py','order44.py')):
    x=open('/srv/dev/projects/ds41-iq1m/clprefill/work/'+a).read()
    for u,v in (('pre43','pre44'),('pre42','pre43'),('build39.sh 43','build39.sh 44'),('build43','build44'),('bounds43','bounds44'),('order43','order44')): x=x.replace(u,v) if u!='pre42' else x.replace(u,'pre43')
    open('/srv/dev/projects/ds41-iq1m/clprefill/work/'+b,'w').write(x)
