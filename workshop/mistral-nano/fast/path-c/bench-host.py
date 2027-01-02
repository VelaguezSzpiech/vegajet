from pathlib import Path
import os
t=Path(os.environ['P'])/'tools/m5n'
s=(t/'m5n_fast_bench.inc').read_text()
def r(x,y):
 global s
 assert s.count(x)==1,x
 s=s.replace(x,y)
r('    std::string op,raw_key,suite;','''    std::string op,raw_key,suite;
    // Keep an independent greedy transcript for each transport and routing
    // policy so interleaving arms never compares two different models.
    std::map<std::string,decltype(e.raw_tokens)> greedy;''')
r('            const auto key=std::to_string(stop)+":"+name+', '            auto key=suite+std::to_string(stop)+":"+name+')
r('            e.seen_split={};\n            if(op=="reverse")','''#ifdef M5N_TURBO_MAX
            key+=":"+std::to_string(e.tail_permille)+":"+std::to_string(e.exact_anchor);
#endif
            e.seen_split={};
            if(op=="reverse")''')
r('                e.check_raw=m && raw_key==key;', '''                if(m && greedy.count(key)) {
                    raw_key=key;
                    e.raw_tokens=greedy.at(key);
                }
                e.check_raw=m && raw_key==key;''')
r('            e.save_shapes=false;','''            if(e.save_raw)greedy[key]=e.raw_tokens;
            e.save_shapes=false;''')
(t/'m5n_fast_bench.inc').write_text(s)
s=(t/'build_engine.sh').read_text()
r('    for name in rf4 rf8 route12','''    tail_objects=""
    case "${M5N_TURBO_MAX:-0}" in
      0) ;;
      80|100)
        if [ "${M5N_INT8_ROWS:-0}" != 1 ]; then
            echo "M5N_TURBO_MAX requires M5N_INT8_ROWS=1" >&2
            exit 1
        fi
        tail_objects="tail tailpick tailgroup4 tailgroup8 tailquick"
        long_flag="$long_flag -DM5N_TURBO_MAX=$M5N_TURBO_MAX";;
      *) echo "Use a validated per-mille budget (80 or 100)." >&2; exit 1;;
    esac
    for name in $tail_objects rf4 rf8 route12''')
r('            route12) k=route;', '''            tail) k=route; flags="$flags -DM5N_GROUP=4 -DM5N_DIRECT_ONLY -DM5N_DIRECT_GROUPED12=1 -DM5N_ROUTE_WAVES=16 -DM5N_TAIL_DIRECT"; max_vgpr=40;;
            tailpick) k=route; flags="$flags -DM5N_GROUP=4 -DM5N_TAIL_PICK"; max_vgpr=40;;
            tailgroup*) k=route; flags="$flags -DM5N_GROUP=${name#tailgroup} -DM5N_TAIL_GROUP"; max_vgpr=40;;
            tailquick) k=quick_row; flags="$flags -DM5N_GROUP=4 -DM5N_TAIL_QUICK"; max_vgpr=40;;
            route12) k=route;''')
(t/'build_engine.sh').write_text(s)
with (t/'compact_abi.txt').open('a') as f:f.write('vj_m5n_tail_pick=72\nvj_m5n_tail_group=48\nvj_m5n_tail_quick=576\n')
