from pathlib import Path
src=Path('integration/tools/m5n/vj_m5n_engine.cpp').read_text()
a=src.index('    struct Backend {',src.index('void serve_lanes('))
b=src.index('        std::vector<int> step(',a)
Path('reconcile/backend.inc').write_text(src[a:b]+'    };\n')
test=Path('audit-admit/probe.cpp').read_text()
test=test.replace('if(!i)fprintf(stderr,"rejected long: neighbour tokens 64 -> %zu\\n",e.resident[1].tokens.size());','assert(e.resident[1].tokens.size()==64);')
test=test.replace('assert(in.offered==1 && p.open());fprintf(stderr,"deadline negatives PASS; intake stall reproduced','assert(!in.offered && p.open() && be.cached.size()==65 && reqs.size()==65);fprintf(stderr,"PASS 64 refusals preserve idle neighbour and allow accepted retry')
Path('reconcile/refusals.cpp').write_text(test)
