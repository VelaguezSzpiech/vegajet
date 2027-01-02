"""Cross coarse and fine ownership widths during one short Card-0 load."""
from pathlib import Path
src=Path('bench.cpp').read_text()
def repl(a,b):
 global src
 assert src.count(a)==1,a
 src=src.replace(a,b)
repl('auto run=[&](Variant* c,bool fine){','auto run=[&](Variant* first,Variant* second,bool fine){')
repl('if(c)q.dispatch(c->kernel','Variant* c=f?second:first;\n                if(c)q.dispatch(c->kernel')
repl('auto capture=[&](Variant* c,bool fine){','auto capture=[&](Variant* c,Variant* other,bool fine){')
repl('run(c,fine);','run(c,other,fine);')
repl('capture(nullptr,false);capture(nullptr,true);','capture(nullptr,nullptr,false);capture(nullptr,nullptr,true);')
repl('for(auto& c:cases){\n            capture(&c,false);capture(&c,true);','for(auto& c:cases)for(auto& other:cases){\n            capture(&c,&other,false);capture(&c,&other,true);')
repl('run(side?&c:nullptr,true)','run(side?&c:nullptr,side?&other:nullptr,true)')
repl('capture(nullptr,true);capture(&c,false);capture(&c,true);','capture(nullptr,nullptr,true);capture(&c,&other,false);capture(&c,&other,true);')
repl('PASS v%u M%u keys=%u block=%u pairs=41','PASS v%u_%u M%u pairs=41')
repl('c.split,m,c.span,c.span*c.split,us[0][20]','c.split,other.split,m,us[0][20]')
Path('mixbench.cpp').write_text(src)
