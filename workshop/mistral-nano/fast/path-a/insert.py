from pathlib import Path
p=Path('tools/m5n/vj_m5n_engine.cpp')
s=p.read_text()
def change(x,y):
 global s
 assert s.count(x)==1,x
 s=s.replace(x,y)
def add(x,z):
 change(x,x+'\n#ifdef M5N_CONCISE\n'+z+'\n#endif')
add('#include "ops/kernels/m5n/vj_m5n_lanes_abi.hpp"','''#include "ops/kernels/m5n/vj_m5n_concise_abi.hpp"
#include "tools/m5n/m5n_concise.hpp"''')
add('struct Kernels {','    vjhsa::Kernel low_a, low_b, low_head;')
add('struct Rank {','''    struct {
        LowA a[vm::concise::outputs]{};
        LowB b[vm::concise::outputs]{};
        float *z=nullptr, *head=nullptr;
    } concise;''')
add('struct Engine {','#include "tools/m5n/m5n_concise.inc"')
add('        Kernels& k = s.k;', '''        k.low_a=K("concise","vj_m5n_low_a");
        k.low_b=K("concise","vj_m5n_low_b");
        k.low_head=K("concise","vj_m5n_low_head");''')
add('        // Consume each block on every rank before the file cache evicts it.', '''        const vm::concise::Adapter adapter;
        for (unsigned tp=0;tp<R;++tp) load_concise(adapter,tp);''')
add('                gemv(s, true, s.hid2, {{b.down, s.part, D}});\n            }', '''            if (thoughts.active && index>=32 && index<40)
                for (auto& s:r) residual_ffn(s,unsigned(index));''')
add('            const float* x = (draft ? s.h : head_in(s)) + size_t(first) * D;', '''            if (thoughts.active && !draft) {
                if (first || rows!=keep) die("concise requires complete decode rows");
                // The Q8 target plane belongs to this invocation. Its inactive
                // rows are left untouched. MTP consumes the original FP32 hb.
                float* dst=fast?reinterpret_cast<float*>(const_cast<uint8_t*>(xq[&s-r])):s.concise.head;
                residual(s,vm::concise::head,x,nullptr,x,dst,fast);
                if (!fast) x=dst;
            }''')
add('        if (recorded && rec_rows != rows) drop_recorded();','''        const bool gated=thoughts.enabled && thoughts.scan(rows,toks);
        if (gated && recorded) drop_recorded();''')
add('        if (!recorded) record_rows(rows);','        thoughts.active=false;')
change('        if (ahead && !use_mtp && !next.empty()) record_rows(next);','''        if (ahead && !use_mtp && !next.empty()
#ifdef M5N_CONCISE
            && !thoughts.enabled
#endif
        ) record_rows(next);''')
change('draft_screen, step_opts, cache; };','draft_screen, step_opts, cache; float concise=0; };')
add('            out.id = q.id, out.ids = std::move(q.ids), out.max_new = q.max_new, out.cache = q.cache ? "" : "0";','            out.concise=q.concise;')
add('            serving[lane] = i;', '''            if (start) e.thoughts.start(lane,unsigned(reqs[i].ids.size()),reqs[i].concise);''')
p.write_text(s)
