"""Generate isolated optional release patch and warm-load A/B snippets from host sources."""
import sys,difflib
from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parent.parent.parent/'src'
candidate=Path('stage')
candidate.mkdir(exist_ok=True)
def replace(a,b,c):
 assert a.count(b)==1,repr(b)
 return a.replace(b,c)
def host(text):
 text=replace(text,'struct Kernels {','''struct Kernels {
#ifdef M5N_STACKED_SELECT
    vjhsa::Kernel stacked_select;
#endif''')
 text=replace(text,'            k.block_score=large(7,"vj_m5n_block_score");','''            k.block_score=large(7,"vj_m5n_block_score");
#ifdef M5N_STACKED_SELECT
            k.stacked_select=K("vj_m5n_stacked_select","vj_m5n_stacked_select");
#endif''')
 line='            s.q.dispatch(s.k.idx_select,mk::IdxSelectArgs{s.score,fine?s.sel:block_ids,cols-1,cols,topk},true,M);'
 text=replace(text,line,'''            const mk::IdxSelectArgs arg{s.score,fine?s.sel:block_ids,cols-1,cols,topk};
#ifdef M5N_STACKED_SELECT
            // Only full rows of the existing stacked selector, never prefill.
            if (lane_step && M<=vm::kLaneMaxRows && index_mode==stacked && topk==2048u) {
                s.q.dispatch(s.k.stacked_select,arg,true,M,1,1,1024);
            } else
#endif
                s.q.dispatch(s.k.idx_select,arg,true,M);''')
 return text
def builder(text,q):
 text=replace(text,'    for name in row_mix up4 up8 down4 down8 $row_down gridf8', '''    stacked_select=
    if [ "${M5N_STACKED_SELECT:-0}" = 1 ]; then
        stacked_select=stacked_select
        long_flag="$long_flag -DM5N_STACKED_SELECT"
    fi
    for name in row_mix up4 up8 down4 down8 $row_down $stacked_select gridf8''')
 text=replace(text,'            row_mix) k=row_mix;',f'''            stacked_select) k=stacked_select; flags="$flags -DM5N_PACKED -DIDX_SHARDS={q}";;
            row_mix) k=row_mix;''')
 return text
paths=['ops/kernels/m5n/vj_m5n_stacked_select.hip','tools/m5n/compact_abi.txt','tools/m5n/vj_m5n_engine.cpp','tools/m5n/build_engine.sh']
for q in (16,32):
 pieces=[]
 for i,p in enumerate(paths):
  a=(src/p).read_text() if i else ''
  b=[lambda:(here/'selector.hip').read_text(),lambda:a+(here/'abi.txt').read_text(),lambda:host(a),lambda:builder(a,q)][i]()
  path=candidate/p
  path.parent.mkdir(parents=True,exist_ok=True)
  path.write_text(b)
  pieces.append(''.join(difflib.unified_diff(a.splitlines(keepends=True),b.splitlines(keepends=True),'a/'+p if a else '/dev/null','b/'+p)))
 (here/f'stacked{q}.patch').write_text(''.join(pieces))
