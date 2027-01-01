from pathlib import Path
s=Path('../integration/tools/m5n/vj_m5n_engine.cpp').read_text()
a=s.index('    struct Backend {',s.index('void serve_lanes(')); b=s.index('        std::vector<int> step(',a)
Path('backend.inc').write_text(s[a:b]+'    };\n')
Path('heat.cpp').write_text(Path('/srv/dev/projects/m5n-fast/tests/test_m5n_heat.cpp').read_text().replace('/tmp/m5n_heat_',str(Path.cwd()/'tmp/m5n_heat_')))
