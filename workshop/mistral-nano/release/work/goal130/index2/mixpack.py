"""Generate one isolated host integration when coarse/fine owners differ."""
from pathlib import Path
import difflib,sys
exec(Path('pack.py').read_text().split('for q,keys in ')[0])
c,f=map(int,sys.argv[1:3])
assert c!=f and c in (1,2,4) and f in (1,2,4)
def mixhost(text):
 text=host(text).replace('vjhsa::Kernel packed_score;','vjhsa::Kernel packed_score[2];')
 text=replace(text,'            k.packed_score=K("vj_m5n_packed_score","vj_m5n_packed_score");','''            k.packed_score[0]=K("vj_m5n_packed_score_coarse","vj_m5n_packed_score");
            k.packed_score[1]=K("vj_m5n_packed_score_fine","vj_m5n_packed_score");''')
 text=replace(text,'''        constexpr unsigned split=M5N_PACKED_SCORE, keys=split==1 ? 128u:64u;
        static_assert(split==1 || split==2 || split==4);
''','')
 text=replace(text,'''            if (packed)
                s.q.dispatch(s.k.packed_score,query,true,fine?M:span.runs,cols/keys,1,keys*split);
            else''','''            if (packed) {
                unsigned split=fine?M5N_SCORE_FINE:M5N_SCORE_COARSE,keys=split==1?128u:64u;
                s.q.dispatch(s.k.packed_score[fine],query,true,fine?M:span.runs,cols/keys,1,keys*split);
            } else''')
 return text
def mixbuild(text):
 kc=128 if c==1 else 64
 kf=128 if f==1 else 64
 text=builder(text,c,kc)
 text=replace(text,'        packed_score=packed_score','        packed_score="packed_score_coarse packed_score_fine"')
 text=replace(text,f'-DM5N_PACKED_SCORE={c}',f'-DM5N_PACKED_SCORE -DM5N_SCORE_COARSE={c} -DM5N_SCORE_FINE={f}')
 mark='            packed_score) k=packed_score;'
 new=f'''            packed_score_fine) k=packed_score; flags="$flags -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -DSCORE_SPLIT={f} -DSCORE_KEYS={kf}";;
            packed_score_coarse) k=packed_score;'''
 return replace(text,mark,new)
candidate=here/f'mixstage{c}{f}'
pieces=[]
for i,p in enumerate(paths):
 a=(src/p).read_text() if i else ''
 b=[lambda:(here/'score.hip').read_text(),lambda:a+(here/'abi.txt').read_text(),lambda:mixhost(a),lambda:mixbuild(a)][i]()
 path=candidate/p
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(b)
 pieces.append(''.join(difflib.unified_diff(a.splitlines(keepends=True),b.splitlines(keepends=True),'a/'+p if a else '/dev/null','b/'+p)))
(here/f'packed{c}_{f}.patch').write_text(''.join(pieces))
