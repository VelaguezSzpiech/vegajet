from pathlib import Path
s=Path('gridbench.cpp').read_text()
a=s.index('      unsigned jg=variant')
b=s.index('      auto run=[&]',a)
s=s[:a]+'''      auto name=std::string("ship/long20_vj_m5n_grid")+(variant&1?"f":"")+std::to_string(width)+".co";
      auto direct=q.load(name,"vj_m5n_grid",modules);
'''+s[b:]
Path('shipbench.cpp').write_text(s)
