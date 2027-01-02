from pathlib import Path
# Trace the outer dispatch group, including promoted subpackets. No control flow changes.
for prefix,source in [('before',Path('vm_engine.cpp')),('after',Path('snap/core/vm_engine.cpp'))]:
 s=source.read_text();i=s.index('    const bool trace_trunk ='); j=s.index('    for (size_t li = 0; li < plan_.launches.size(); ++li) {',i); k=s.index('        const vmplan::Launch& l = plan_.launches[li];',j)
 s=s[:i]+'    size_t owner=0;\n'+s[i:k]+'        owner=li;\n'+s[k:]
 s=s.replace('            ++packet_count;\n            bar_count', '''            const auto& group=plan_.launches[owner];
            std::fprintf(stderr,"owner %zu %zu %d %s %s %u\\n",packet_count+1,owner,group.layer,group.tag.c_str(),group.roles.empty()||group.roles[0].empty()?"-":group.roles[0].c_str(),bd.kernarg_bytes);
            ++packet_count;
            bar_count''',1)
 if prefix=='before': s=s.replace('"core/ds41_prefill_trunk.hpp"','"orig/core/ds41_prefill_trunk.hpp"')
 Path(prefix+'_trace.cpp').write_text(s)

