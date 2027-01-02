# Host-only count pass, derived from fake queue fixture. No dispatch to a card.
from pathlib import Path
import subprocess as sp,os
O=Path('/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg'); R=Path('/srv/dev/opt/therock-7.12');h=O/'headers'
env=dict(os.environ,TMPDIR=str(O),VJ_Q4_MAX_ROWS='96',VJ_Q4_SCAN_SPLIT='47',VJ_Q4_CACHE_PACKED='1',VJ_Q4_KV_SPLIT='1',VJ_Q4_GTT_VERIFY='1',VJ_Q4_GTT_INPUTS='1',VJ_Q4_RAW_INPUTS='1',VJ_Q4_AR_SPLIT='1',VJ_Q4_AR_STRIPE='1')
p=(O/'flags19.cpp').read_text(); p=p[:p.index(' for(auto [n,m]')]+'''\n  setenv("VJ_Q4_PAR_RECORD","0",1);
  for(auto [n,m]:{std::pair{30u,52u},{16u,29u}}){
    auto shape=e.verify_shape(m,118082,n);
    e.record_step(shape,true);
    for(auto& r:e.rs)r.q.discard();
    record19::counts.clear();
    {record19::Scope s; e.record_step(shape,true);}
    std::vector<std::pair<unsigned,std::string>> sorted;
    unsigned total=0;for(auto& it:record19::counts){sorted.emplace_back(it.second,it.first);total+=it.second;}
    std::sort(sorted.rbegin(),sorted.rend());
    printf("chats %u rows %u getenv calls %u unique %zu\\n",n,m,total,sorted.size());
    for(auto& [cnt,name]:sorted)printf("%4u %s\\n",cnt,name.c_str());
    for(auto& r:e.rs)r.q.discard();
  }
}\n''';(O/'count19.cpp').write_text(p)
hdr=Path('work/flags19.hpp').read_text().replace('namespace record19 {','#include <map>\n#include <string>\nnamespace record19 {\ninline std::map<std::string,unsigned> counts;').replace(' static thread_local uint64_t seen=0;',' ++counts[key.name];\n static thread_local uint64_t seen=0;')
(O/'count19.hpp').write_text(hdr)
sp.run(['nice','-n','19','g++','-std=c++20','-O2','-include',O/'count19.hpp','-I'+str(O/'dynamic'),'-I'+str(h),'-Isrc','-I'+str(R/'include'),O/'count19.cpp',*O.parents[1].glob('*.o'),'-L'+str(R/'lib'),'-lhsa-runtime64','-pthread','-Wl,-rpath,'+str(R/'lib'),'-o',O/'count19'],env=env,check=True)
sp.run(['nice','-n','19',O/'count19'],env=env,check=True)
