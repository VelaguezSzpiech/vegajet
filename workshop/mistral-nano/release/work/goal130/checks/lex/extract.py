from pathlib import Path
from unittest.mock import patch
import os,hashlib
out=Path(__file__).resolve().parent
W=out.parents[1]
os.chdir(W)
os.environ['T']=str(W.parents[1]/'src/tools/m5n')
def compare(path,data,*arg,**kw):
 assert path.is_file() and path.read_text()==data,str(path)
 print('exact',path)
 return len(data)
def no_mkdir(path,**kw): assert path.is_dir()
def no_symlink(*a,**kw):raise AssertionError(a)
with patch.object(Path,'write_text',compare),patch.object(Path,'mkdir',no_mkdir),patch.object(Path,'symlink_to',no_symlink):
 exec(Path('gen8.py').read_text(),{})
def modules(d):
 return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(d).glob('*.co')}
old=modules('fullset');new=modules('wordset')
assert len(old)==121 and len(new)==122 and new==old|{'long20_lexical.co':hashlib.sha256(Path('lex/lexical.co').read_bytes()).hexdigest()}
print('exact all 122 modules')
src=Path('words.cpp').read_text();inc=Path('lex/driver.inc').read_text()
def section(raw,start,end):
 i=raw.index(start)
 return raw[i:raw.index(end,i)]
pol=section(src,'static int word_policy=5;','struct Rank {')
calc=section(inc,'            auto w = screen_head(s);','                auto norm =')
calc=calc[:calc.rindex('            if (n >= 8')]
base=next(l for l in inc.splitlines() if 'base += n>=8 && more_words()?' in l)
decode=section(inc,'            if(n>=8 && more_words()){','        }\n        return out;')
(out/'pol.inc').write_text(pol)
(out/'width.inc').write_text(calc)
(out/'base.inc').write_text(base+'\n')
(out/'decode.inc').write_text(decode)

