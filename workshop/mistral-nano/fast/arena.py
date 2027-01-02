from pathlib import Path
d=Path('tools/m5n')
def edit(name, *changes):
 p=d/name
 s=p.read_text()
 for a,b in changes:
  assert a in s,a
  s=s.replace(a,b)
 p.write_text(s)
edit('m5n_lane_sched.hpp',('#include "ops/kernels/m5n/vj_m5n_lanes_abi.hpp"','#include "ops/kernels/m5n/vj_m5n_lanes_abi.hpp"\n#include "tools/m5n/m5n_arena.hpp"'),
('uint64_t hit = 0;', '''#ifdef M5N_FAST_ARENA
                if (!arena::available(at, reqs, i, queued)) continue;
#endif
                uint64_t hit = 0;'''))
edit('vj_m5n_engine.cpp',
('constexpr uint32_t kCtxCap = 250880u * vm::kLaneMaxLanes;', '''#ifdef M5N_FAST_ARENA
constexpr uint32_t kCtxCap = vm::arena::rows;
static_assert(vm::arena::limit == vm::kPositionMask+1);
static_assert(kCtxCap < (1u<<24) && uint64_t(kCtxCap)*mk::kKvRow < (1ull<<31));
#else
constexpr uint32_t kCtxCap = 250880u * vm::kLaneMaxLanes;
#endif'''),
('uint32_t lanes = 1, lane = 0, ctx_rows = kCtxCap;', '''uint32_t lanes = 1, lane = 0, ctx_rows = kCtxCap;
    uint32_t lane_stride() const {
#ifdef M5N_FAST_ARENA
        return vm::arena::stride;
#else
        return ctx_rows;
#endif
    }
    bool valid_row(uint32_t l,uint32_t p) const {
#ifdef M5N_FAST_ARENA
        return vm::arena::fits(l,uint64_t(p)+1);
#else
        return l < lanes && p < ctx_rows;
#endif
    }'''),
('d * int64_t(size_t(ctx_rows)', 'd * int64_t(size_t(lane_stride())'),
('w.lane >= lanes || w.pos >= ctx_rows','!valid_row(w.lane,w.pos)'),
('lane_table(rows, ctx_rows)','lane_table(rows, lane_stride())'),
('if (base + rows > ctx_rows) die("context capacity exceeded");','if (!rows || uint64_t(base)+rows > ctx_rows || !valid_row(lane,base+rows-1)) die("context capacity exceeded");'),
('if (at >= ctx_rows) die("context capacity exceeded");','if (!valid_row(lane,at)) die("context capacity exceeded");'),
('if(max_k==0 && lanes==10','if(max_k==0 && (lanes==10 || lanes==4)'),
('    if (kResident && (lanes != int(vm::kLaneMaxLanes)', '''#ifdef M5N_FAST_ARENA
    if (lanes != 4 || !serve || spec != "mtp" || chunk != 32 || !cache_mb || std::getenv("M5N_PRIVATE"))
        die("fast requires --serve --lanes 4 --spec mtp --chunk 32 with cache and no swarm fixture");
    e.ctx_rows = vm::arena::limit;
#else
    if (kResident && (lanes != int(vm::kLaneMaxLanes)'''),
('    e.legacy = legacy_kernels;', '#endif\n    e.legacy = legacy_kernels;'),
('            serving[lane] = i;', '''#ifdef M5N_FAST_ARENA
            if (start) {
                const uint64_t count=reqs[i].ids.size()+uint64_t(reqs[i].max_new);
                if (!vm::arena::fits(lane,count)) die("arena capacity exceeded");
                // The pool checked all live allocations before assigning the lane.
                // Discard any idle neighbour checkpoint whose KV will be overwritten.
                auto& neighbour=e.resident[lane^1].tokens;
                if (vm::arena::overlaps(lane,count,lane^1,neighbour.size())) {
                    neighbour.clear();
                    e.approximate[lane^1]=false;
                    e.exact_rows[lane^1]=0;
                }
            }
#endif
            serving[lane] = i;'''),
('s.score+M*32768','s.score+M*131072'),
('const uint32_t cols=fine?16384:32768;', '''uint32_t last=span.runs ? 0 : span.lane_rows+M-1;
            if(span.runs) for(uint32_t i=0;i<M;++i) last=std::max(last,span.row[i]&vm::kPositionMask);
            const uint32_t cols=fine?16384u:std::max(32768u,((last/8+128)&~127u));'''),
('if (lane_step && M<=vm::kLaneMaxRows && index_mode==stacked','if (cols<=32768 && lane_step && M<=vm::kLaneMaxRows && index_mode==stacked'),
('vm::LineSource input(STDIN_FILENO);','vm::LineSource input(STDIN_FILENO,16u<<20);'))
edit('m5n_spec_engine.inc',('lane_table(rows, ctx_rows)','lane_table(rows, lane_stride())'),('w.lane >= lanes || w.pos >= ctx_rows','!valid_row(w.lane,w.pos)'))
edit('m5n_retained.inc',('delta * ctx_rows *','delta * lane_stride() *'))
for n in ['vj_m5n_packed_score.hip','vj_m5n_lanes_large.hip']:
 p=Path('ops/kernels/m5n')/n
 s=p.read_text()
 assert s.count('32768')==1
 p.write_text(s.replace('32768','131072'))
edit('build_engine.sh',('long_flag="$long_flag -DM5N_PACKED -DM5N_LOAD_SSE2"','long_flag="$long_flag -DM5N_PACKED -DM5N_LOAD_SSE2 -DM5N_FAST_ARENA"'))
