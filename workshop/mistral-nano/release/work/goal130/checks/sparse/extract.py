# Extract the exact production lane packing and row decoding helpers, keeping all output local.
from pathlib import Path
src=Path(__file__).resolve().parents[4]/'src'
engine=(src/'tools/m5n/vj_m5n_engine.cpp').read_text()
dev=src/'ops/kernels/m5n'
rows=(dev/'vj_m5n_lanes_rows.hiph').read_text()
op=(dev/'m5n_dev.hiph').read_text()
def section(data,mark,end):
    i=data.index(mark)
    return data[i:data.index(end,i)]
packed=section(engine,'    static vm::LaneRows lane_table','    // Records the step')
decoded=section(rows,'struct RowAt','}  // namespace').replace('__device__ __forceinline__','inline')
perm=section(op,'static inline uint32_t perm8','#else')
Path('lane.inc').write_text(packed+'\nnamespace {\nusing namespace vegajet::m5n;\n'+decoded+'}\n'+perm)

