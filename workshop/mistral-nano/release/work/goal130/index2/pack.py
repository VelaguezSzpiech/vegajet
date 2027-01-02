"""Generate candidate-specific release patches without touching the live source."""
from pathlib import Path
import difflib
here=Path(__file__).resolve().parent
src=here.parent.parent.parent/'src'
def replace(a,b,c):
 assert a.count(b)==1,repr(b)
 return a.replace(b,c)
def host(text):
 text=replace(text,'struct Kernels {','''struct Kernels {
#ifdef M5N_PACKED_SCORE
    vjhsa::Kernel packed_score;
#endif''')
 mark='            k.block_score=large(7,"vj_m5n_block_score");'
 text=replace(text,mark,mark+'''
#ifdef M5N_PACKED_SCORE
            k.packed_score=K("vj_m5n_packed_score","vj_m5n_packed_score");
#endif''')
 mark='        auto* block_ids=reinterpret_cast<uint32_t*>(s.score+M*32768);'
 text=replace(text,mark,mark+'''
#ifdef M5N_PACKED_SCORE
        constexpr unsigned split=M5N_PACKED_SCORE, keys=split==1 ? 128u:64u;
        static_assert(split==1 || split==2 || split==4);
        bool packed=lane_step && span.m==M && M<=vm::kLaneMaxRows &&
                    span.runs && index_mode==stacked && topk==2048u;
        for(unsigned i=0;packed && i<span.runs;++i)
            packed=(span.run[i]>>8)>=1u && (span.run[i]>>8)<=3u;
#endif''')
 mark='            s.q.dispatch(s.k.block_score,vm::IdxScoreLanesKA{{b.ikey,s.iqrow,s.iw,s.score,fine,cols},span},true,M,cols/64,1,64);'
 text=replace(text,mark,'''            const vm::IdxScoreLanesKA query{{b.ikey,s.iqrow,s.iw,s.score,fine,cols},span};
#ifdef M5N_PACKED_SCORE
            if (packed)
                s.q.dispatch(s.k.packed_score,query,true,fine?M:span.runs,cols/keys,1,keys*split);
            else
#endif
                s.q.dispatch(s.k.block_score,query,true,M,cols/64,1,64);''')
 return text
def builder(text,q,keys):
 text=replace(text,'    for name in row_mix up4 up8 down4 down8 $row_down $stacked_select gridf8','''    packed_score=
    if [ "${M5N_PACKED_SCORE:-0}" = 1 ]; then
        packed_score=packed_score
        long_flag="$long_flag -DM5N_PACKED_SCORE='''+str(q)+'''"
    fi
    for name in row_mix up4 up8 down4 down8 $row_down $stacked_select $packed_score gridf8''')
 mark='            stacked_select) k=stacked_select;'
 text=replace(text,mark,f'''            packed_score) k=packed_score; flags="$flags -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -DSCORE_SPLIT={q} -DSCORE_KEYS={keys}";;
            stacked_select) k=stacked_select;''')
 return text
paths=['ops/kernels/m5n/vj_m5n_packed_score.hip','tools/m5n/compact_abi.txt','tools/m5n/vj_m5n_engine.cpp','tools/m5n/build_engine.sh']
for q,keys in [(1,128),(2,64),(4,64)]:
 candidate=here/('stage'+str(q))
 pieces=[]
 for i,p in enumerate(paths):
  a=(src/p).read_text() if i else ''
  b=[lambda:(here/'score.hip').read_text(),lambda:a+(here/'abi.txt').read_text(),lambda:host(a),lambda:builder(a,q,keys)][i]()
  path=candidate/p
  path.parent.mkdir(parents=True,exist_ok=True)
  path.write_text(b)
  pieces.append(''.join(difflib.unified_diff(a.splitlines(keepends=True),b.splitlines(keepends=True),'a/'+p if a else '/dev/null','b/'+p)))
 (here/f'packed{q}.patch').write_text(''.join(pieces))
